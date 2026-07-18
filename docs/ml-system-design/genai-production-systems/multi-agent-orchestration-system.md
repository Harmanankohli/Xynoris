---
title: Multi-Agent Orchestration System
tags:
  - ml-system-design
  - genai
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Multi-Agent Orchestration System

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Multi-Agent Orchestration](../../genai/agentic-systems/multi-agent-orchestration.md)
    - [Agent Architectures](../../genai/agentic-systems/agent-architectures.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A multi-agent orchestration system is like a project manager that assigns subtasks to specialized AI workers: a researcher agent, a writer agent, a coder agent — each with their own tools and context window. The orchestrator decides who to call next based on the current state of the task, collects their results, and assembles the final answer. The engineering challenge is keeping all these agents in sync, handling failures gracefully, and preventing runaway agents from looping forever or spending unlimited money.

## Problem Statement

Design a platform for building, deploying, and managing multi-agent AI systems where specialized agents collaborate to complete complex tasks. The platform must handle routing, memory, tool access, safety, and observability across agent interactions.

---

## Why This Matters

Single-agent systems hit capability ceilings. Complex tasks require decomposition, specialization, and coordination. Multi-agent systems unlock this but introduce distributed systems challenges: state management, failure handling, cost control, and debugging.

Interviewers ask this to test your ability to design a distributed AI system with real-world constraints around reliability, cost, and safety.

---

## Agent Patterns

### Single Agent

One agent with tools handles everything. Simple but doesn't scale to complex tasks.

```text
User → Agent (with tools) → Response
```

### Supervisor-Agent

A supervisor decomposes tasks and delegates to specialist agents.

```text
User → Supervisor → Research Agent
                   → Writing Agent
                   → Code Agent
                   → Response
```

### Hierarchical

Multi-level delegation tree. Each supervisor manages a subset of agents.

```text
User → Orchestrator → Research Lead → Web Search Agent
                                     → Document Agent
                     → Writing Lead → Draft Agent
                                    → Edit Agent
```

### Parallel

Multiple agents work on the same task independently, results are merged.

```text
User → [Agent A, Agent B, Agent C] → Merger → Response
```

| Pattern | Complexity | Best for |
|---------|-----------|----------|
| Single | Low | Simple tool-use tasks |
| Supervisor | Medium | Multi-step tasks with clear decomposition |
| Hierarchical | High | Complex workflows with natural team structure |
| Parallel | Medium | Tasks benefiting from diverse approaches |

---

## Orchestration

### Task Routing

```mermaid
graph TB
    A[Incoming Task] --> B[Task Analyzer]
    B --> C{Complexity Assessment}
    C -->|Simple| D[Single Agent]
    C -->|Multi-step| E[Supervisor Agent]
    C -->|Complex| F[Hierarchical Orchestrator]

    E --> G[Route to Specialist]
    G --> H[Research Agent]
    G --> I[Code Agent]
    G --> J[Writing Agent]

    H --> K[Result Aggregator]
    I --> K
    J --> K
    K --> L[Final Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Routing decisions based on:
- Task complexity (number of steps, domains involved)
- Required tools (which agents have access to needed capabilities)
- Latency requirements (parallel vs sequential execution)
- Cost budget (more agents = more tokens)

### Failure Handling

```python
class AgentExecutor:
    async def run(self, task: Task, max_retries: int = 2) -> Result:
        for attempt in range(max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    self.agent.execute(task),
                    timeout=task.timeout_seconds
                )
                if self.validate(result):
                    return result
                # Validation failed — retry with feedback
                task.add_feedback(f"Previous attempt failed validation: {result.errors}")
            except TimeoutError:
                task.add_feedback("Previous attempt timed out.")
            except Exception as e:
                if attempt == max_retries:
                    return Result(status="failed", error=str(e))
                task.add_feedback(f"Error: {e}")

        return Result(status="failed", error="Max retries exceeded")
```

### Timeout Management

| Level | Timeout | Action |
|-------|---------|--------|
| Individual tool call | 30s | Retry or skip |
| Single agent turn | 120s | Cancel agent, report partial |
| Full orchestration | 600s | Abort task, return partial results |
| User-facing | 30s | Stream partial progress |

---

## Memory Architecture

```mermaid
graph TB
    subgraph "Memory Layers"
        A["Short-Term: Conversation Context"]
        B["Working: Task State"]
        C["Long-Term: Persistent Storage"]
    end

    A -->|Current conversation| D[Token Window]
    B -->|Task artifacts| E[Shared State Store]
    C -->|User history, facts| F[Vector DB + Key-Value Store]

    D --> G[Agent]
    E --> G
    F --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Short-Term Memory

Current conversation context. Lives in the token window. Managed via:
- Sliding window (drop oldest messages)
- Summarization (compress older context)
- Relevance filtering (keep only task-relevant messages)

### Working Memory

Task-level state shared across agents:
```python
@dataclass
class TaskState:
    task_id: str
    artifacts: dict[str, Any]     # Intermediate outputs
    decisions: list[Decision]     # Key decisions made
    status: str                   # Current progress
    budget_remaining: float       # Token/cost budget
    agent_history: list[AgentTurn] # Who did what
```

### Long-Term Memory

Persistent across sessions:
- User preferences and history
- Learned facts and corrections
- Past task outcomes for similar requests

Storage: Vector DB for semantic search + KV store for structured data.

---

## Tool Integration

### MCP Protocol

Model Context Protocol provides standardized tool access:

```mermaid
graph LR
    A[Agent] --> B[MCP Client]
    B --> C["MCP Server: Database"]
    B --> D["MCP Server: Web Search"]
    B --> E["MCP Server: Code Sandbox"]
    B --> F["MCP Server: File System"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Benefits: standardized interface, permission management, tool discovery.

For comprehensive coverage of MCP, see [MCP Deep Dive](../../genai/agentic-systems/mcp-deep-dive.md).

### Sandboxed Code Execution

```python
class CodeSandbox:
    def execute(self, code: str, language: str, timeout: int = 30) -> Result:
        container = self.create_container(
            image=f"{language}-sandbox",
            memory_limit="512MB",
            cpu_limit="0.5",
            network_access=False,  # Isolated
            timeout=timeout
        )
        result = container.run(code)
        container.cleanup()
        return result
```

Security constraints:
- No network access by default
- Filesystem scoped to working directory
- Resource limits (memory, CPU, time)
- No access to host environment variables

---

## Agent Handoffs

### A2A Protocol

Agent-to-Agent communication for direct collaboration. For comprehensive coverage of A2A, see [A2A Deep Dive](../../genai/agentic-systems/a2a-deep-dive.md). For a full system design focused on these protocols, see [Agent Interoperability Platform](agent-interoperability-platform.md).

```python
# Agent A needs data from Agent B
handoff = HandoffRequest(
    from_agent="research",
    to_agent="database",
    task="Retrieve user purchase history for user_id=12345",
    context={"query_params": {"date_range": "last_90_days"}},
    timeout=30
)
result = await orchestrator.execute_handoff(handoff)
```

### Context Transfer

When handing off between agents, package relevant context:

```python
def prepare_handoff_context(current_state: TaskState, target_agent: str) -> dict:
    return {
        "task_summary": current_state.summary,
        "relevant_artifacts": current_state.get_artifacts_for(target_agent),
        "constraints": current_state.constraints,
        "budget_remaining": current_state.budget_remaining,
        "conversation_so_far": current_state.compress_history(max_tokens=2000)
    }
```

---

## Observability

### Tracing

Every orchestration gets a trace with nested spans:

```text
Trace: task_abc123
├── Supervisor: decompose_task (120ms, 450 tokens)
├── Research Agent: web_search (1.2s, 1200 tokens)
│   └── Tool: search_api (800ms)
├── Code Agent: generate_script (2.1s, 3400 tokens)
│   └── Tool: sandbox_execute (1.5s)
├── Supervisor: synthesize_results (800ms, 2100 tokens)
└── Total: 4.2s, 7150 tokens, $0.023
```

### Cost Attribution

```mermaid
graph TB
    A["Task Cost: $0.023"] --> B["Supervisor: $0.003"]
    A --> C["Research: $0.008"]
    A --> D["Code: $0.010"]
    A --> E["Synthesis: $0.002"]

    C --> C1["LLM: $0.005"]
    C --> C2["Search API: $0.003"]

    D --> D1["LLM: $0.007"]
    D --> D2["Sandbox: $0.003"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Track per-agent, per-tool, per-task costs. Set budgets at task and user levels.

---

## Safety

### Budget Limits

```python
class SafetyGuardrails:
    def __init__(self):
        self.max_tokens_per_task = 50_000
        self.max_cost_per_task = 0.50
        self.max_agent_depth = 3
        self.max_tool_calls_per_agent = 20
        self.blocked_tools = {"file_delete", "network_external"}

    def check_before_execution(self, plan: ExecutionPlan) -> bool:
        if plan.estimated_tokens > self.max_tokens_per_task:
            raise BudgetExceededError("Token limit exceeded")
        if plan.depth > self.max_agent_depth:
            raise DepthLimitError("Too many delegation levels")
        return True
```

### Human-in-the-Loop

Trigger human review when:
- Task cost exceeds threshold
- Destructive actions requested (delete, send, publish)
- Agent is uncertain (confidence < threshold)
- Safety-sensitive domain (finance, healthcare, legal)

```python
async def maybe_escalate(task: Task, result: Result) -> Result:
    if result.confidence < 0.7:
        return await request_human_review(task, result)
    if task.has_destructive_actions():
        return await request_human_approval(task, proposed_actions)
    return result
```

### Rollback

Checkpoint state at each major step. On failure:
1. Stop all running agents
2. Return to last checkpoint
3. Report partial results to user
4. Offer retry with modified approach

---

## Scale

### Concurrent Sessions

```mermaid
graph TB
    subgraph "Load Balancer"
        A[Session Router]
    end

    subgraph "Worker Pool"
        B["Worker 1: Sessions 1-100"]
        C["Worker 2: Sessions 101-200"]
        D["Worker N: Sessions N*100..."]
    end

    subgraph "Shared State"
        E["Redis: Session State"]
        F["PostgreSQL: Task History"]
        G["S3: Artifacts"]
    end

    A --> B
    A --> C
    A --> D
    B --> E
    C --> E
    D --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

Stateful session management:
- Session state in Redis (fast reads/writes)
- Task history in PostgreSQL (durable)
- Large artifacts in S3 (blob storage)
- Sticky sessions for conversation continuity

---

## Interview Tips

**Start with:** "I'd choose the simplest agent pattern that works and add complexity only when needed. Most tasks don't need more than a supervisor-agent pattern."

**Key decisions to discuss:**
1. When to use multi-agent vs single agent with more tools
2. How to manage shared state without tight coupling
3. Cost control strategies (token budgets, early termination)

**Common follow-ups:**
- "How do you debug a multi-agent failure?" → Distributed tracing, replay from checkpoint, agent-level logging
- "What about agent loops?" → Max depth, max turns, circuit breakers on repeated failures
- "How do you handle conflicting agent outputs?" → Supervisor synthesis, confidence-weighted voting, human escalation

**Anti-patterns to mention:**
- Over-engineering with hierarchical patterns when supervisor suffices
- No cost budgets (agents can burn unlimited tokens)
- Sharing full conversation history between all agents (context bloat)
- No timeout management (one stuck agent blocks everything)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Which agent pattern is recommended as the default starting point for most multi-step tasks?", "options": ["Hierarchical with multiple delegation levels", "Supervisor-agent with a single supervisor", "Parallel agents with a merger", "Single agent with more tools"], "correct": 1, "explanation": "The supervisor-agent pattern is recommended as the starting point because it provides clear task decomposition and delegation without the complexity of multi-level hierarchies. Most tasks don&#39;t need more than one level of supervision."}, {"question": "What is the maximum orchestration timeout recommended for a full multi-agent task?", "options": ["30 seconds", "120 seconds", "600 seconds", "No timeout — let agents run until complete"], "correct": 2, "explanation": "The full orchestration timeout is 600 seconds (10 minutes). This prevents runaway agent loops from consuming unlimited resources. Individual tool calls timeout at 30s, single agent turns at 120s, and user-facing responses stream partial progress after 30s."}, {"question": "What are the three memory layers in a multi-agent system?", "options": ["Cache, database, and file storage", "Short-term (conversation context), working (task state), and long-term (persistent storage)", "Input, processing, and output memory", "User, system, and agent memory"], "correct": 1, "explanation": "Short-term memory lives in the token window (current conversation), working memory stores task-level state shared across agents (artifacts, decisions, budget), and long-term memory persists across sessions in vector DB and key-value stores."}, {"question": "When should human-in-the-loop escalation be triggered in a multi-agent system?", "options": ["For every agent decision to ensure safety", "When task cost exceeds threshold, destructive actions requested, agent confidence is low, or domain is safety-sensitive", "Only when the agent explicitly requests it", "Never — agents should be fully autonomous"], "correct": 1, "explanation": "Human escalation should trigger for high-cost decisions, destructive actions (delete, send, publish), low-confidence outputs, and safety-sensitive domains (finance, healthcare, legal). This balances autonomy with appropriate oversight."}, {"question": "What is the purpose of the MCP (Model Context Protocol) in multi-agent systems?", "options": ["To define how agents communicate with each other directly", "To provide standardized tool access with permission management and tool discovery", "To manage memory across agent sessions", "To handle load balancing across agent instances"], "correct": 1, "explanation": "MCP provides a standardized interface for agents to access external tools (databases, web search, code sandbox, file system). It handles permission management, tool discovery, and interface standardization, decoupling tool implementation from agent logic."}]'></div>
