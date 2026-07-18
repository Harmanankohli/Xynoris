---
title: Multi-Agent Orchestration
tags:
  - genai
  - agentic-systems
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Multi-Agent Orchestration

## TL;DR

Multi-agent systems trade simplicity for capability — coordinating multiple specialized LLM agents costs you in state sharing complexity, error propagation, and orchestration overhead. Patterns include **sequential pipelines**, **parallel fan-out/fan-in**, **hierarchical delegation**, and **dynamic routing**. Use multi-agent only when the task complexity justifies the coordination cost.

**Interview key**: The hard problems are state sharing, error propagation, and knowing when to use multi-agent vs. a single agent.

???+ eli5 "🧸 Explain Like I'm 5"
    One AI agent is like one person. Multi-agent orchestration is like a team: a manager agent breaks a big task into pieces, hands each piece to a specialist agent, and assembles the results. It's more powerful than one agent alone, but harder to coordinate — like managing a team vs. doing the work yourself. The key question is always: is the task complex enough to justify the coordination overhead?

---

## Intuition — The Assembly Line Analogy

A single artisan can build a chair, but building a car requires an assembly line. Each station specializes: welding, painting, wiring, inspection. The line has a coordinator (conveyor belt) that moves parts between stations and handles failures (rework loops).

Multi-agent orchestration is the same: each agent is a specialist station. The orchestrator is the conveyor belt — it routes work, manages state, handles failures, and assembles the final output. The key insight: specialization improves quality, but coordination adds overhead. Use multi-agent only when the task complexity justifies the cost.

---

## How It Works

### 1. Sequential Pipeline

Agents run in order. Each agent's output becomes the next agent's input.

```mermaid
flowchart LR
    U[User Input] --> A1[Researcher Agent]
    A1 -->|Findings| A2[Analyst Agent]
    A2 -->|Analysis| A3[Writer Agent]
    A3 -->|Draft| A4[Reviewer Agent]
    A4 -->|Final| O[Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Use case**: Content generation (research → draft → review), data processing pipelines.

### 2. Parallel Fan-Out / Fan-In

Multiple agents work on the same input concurrently. A combiner merges results.

```mermaid
flowchart TD
    U[User Input] --> S[Splitter]
    S --> A1["Agent A: Perspective 1"]
    S --> A2["Agent B: Perspective 2"]
    S --> A3["Agent C: Perspective 3"]
    A1 --> C[Combiner / Aggregator]
    A2 --> C
    A3 --> C
    C --> O[Merged Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Use case**: Debate patterns, ensemble analysis, multi-perspective evaluation.

### 3. Hierarchical Delegation

A supervisor agent decomposes tasks and delegates to worker agents, potentially recursively.

```mermaid
flowchart TD
    U[Complex Task] --> S[Supervisor]
    S -->|Subtask 1| W1[Worker A]
    S -->|Subtask 2| W2[Worker B]
    S -->|Subtask 3| W3[Worker C]
    W1 --> S
    W2 --> S
    W3 --> S
    S -->|Synthesized| O[Final Output]

    W2 -->|Sub-subtask| W2a[Specialist X]
    W2a --> W2

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Use case**: Software engineering tasks, complex research, project planning.

### 4. Dynamic Routing

A router agent inspects each input and dynamically selects the best agent.

```mermaid
flowchart TD
    U[User Input] --> R[Router Agent]
    R -->|Billing query| A1[Billing Agent]
    R -->|Technical issue| A2[Tech Support Agent]
    R -->|Sales inquiry| A3[Sales Agent]
    R -->|Complex| A4[General Agent]
    A1 --> O[Response]
    A2 --> O
    A3 --> O
    A4 --> O

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Use case**: Customer support, multi-domain assistants, tool selection.

### Supervisor-Worker Interaction

```mermaid
sequenceDiagram
    participant U as User
    participant S as Supervisor
    participant W1 as Worker A
    participant W2 as Worker B
    participant W3 as Worker C

    U->>S: Complex task
    S->>S: Decompose task
    S->>W1: Subtask 1
    S->>W2: Subtask 2
    S->>W3: Subtask 3
    W1-->>S: Result A
    W2-->>S: Result B
    W3-->>S: Result C
    S->>S: Synthesize results
    S-->>U: Final output
```

### 5. Collaborative / Debate Pattern

Agents argue different positions and a judge synthesizes the best answer.

```mermaid
flowchart TD
    U[Question] --> A1["Agent: Pro Argument"]
    U --> A2["Agent: Con Argument"]
    A1 --> D[Debate Round]
    A2 --> D
    D -->|Round 2| A1
    D -->|Round 2| A2
    D -->|After N rounds| J[Judge Agent]
    J --> O[Balanced Answer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Use case**: Decision-making, code review, fact-checking.

---

## Code Implementation

### LangGraph Multi-Agent Supervisor

```python
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Annotated, Literal
import operator

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next: str
    scratchpad: dict

# Agent nodes
def researcher(state: AgentState) -> AgentState:
    # Research agent with web search tools
    response = call_llm(
        system="You are a research specialist. Find relevant information.",
        messages=state["messages"],
        tools=[web_search, arxiv_search]
    )
    return {"messages": [response], "scratchpad": {**state["scratchpad"], "research": response.content}}

def coder(state: AgentState) -> AgentState:
    # Code agent with code execution tools
    response = call_llm(
        system="You are a code specialist. Write and test code.",
        messages=state["messages"],
        tools=[python_repl, file_editor]
    )
    return {"messages": [response], "scratchpad": {**state["scratchpad"], "code": response.content}}

def writer(state: AgentState) -> AgentState:
    # Writer agent with no tools, just synthesis
    response = call_llm(
        system="You are a technical writer. Synthesize findings into clear prose.",
        messages=state["messages"]
    )
    return {"messages": [response], "scratchpad": {**state["scratchpad"], "writing": response.content}}

# Supervisor routing
def supervisor(state: AgentState) -> dict:
    response = call_llm(
        system="""You are a supervisor. Route to the best agent:
        - "researcher" for information gathering
        - "coder" for code tasks
        - "writer" for synthesis and writing
        - "FINISH" when the task is complete""",
        messages=state["messages"]
    )
    next_agent = extract_routing_decision(response)
    return {"next": next_agent}

def router(state: AgentState) -> Literal["researcher", "coder", "writer", "__end__"]:
    if state["next"] == "FINISH":
        return "__end__"
    return state["next"]

# Build graph
graph = StateGraph(AgentState)
graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("coder", coder)
graph.add_node("writer", writer)

graph.set_entry_point("supervisor")
graph.add_conditional_edges("supervisor", router)
graph.add_edge("researcher", "supervisor")
graph.add_edge("coder", "supervisor")
graph.add_edge("writer", "supervisor")

app = graph.compile()
result = app.invoke({"messages": [{"role": "user", "content": "Build a sentiment analysis tool"}], "scratchpad": {}})
```

### Parallel Fan-Out with Aggregation

```python
import asyncio
from langgraph.graph import StateGraph, END

async def analyst_positive(state: AgentState) -> AgentState:
    return {"scratchpad": {**state["scratchpad"], "positive": "bull case analysis"}}

async def analyst_negative(state: AgentState) -> AgentState:
    return {"scratchpad": {**state["scratchpad"], "negative": "bear case analysis"}}

async def aggregator(state: AgentState) -> AgentState:
    synthesis = call_llm(
        system="Synthesize the bull and bear cases into a balanced view.",
        messages=[{"role": "user", "content": f"Bull: {state['scratchpad']['positive']}\nBear: {state['scratchpad']['negative']}"}]
    )
    return {"messages": [synthesis]}

graph = StateGraph(AgentState)
graph.add_node("analyst_pos", analyst_positive)
graph.add_node("analyst_neg", analyst_negative)
graph.add_node("aggregator", aggregator)

graph.set_entry_point("analyst_pos")
graph.set_entry_point("analyst_neg")  # Both start in parallel (LangGraph handles this)
graph.add_edge("analyst_pos", "aggregator")
graph.add_edge("analyst_neg", "aggregator")
graph.add_edge("aggregator", END)

app = graph.compile()
```

### Crew AI Pattern (Higher-Level Abstraction)

```python
from crewai import Agent, Task, Crew

# Define specialized agents
researcher = Agent(
    role="Research Analyst",
    goal="Find comprehensive information about the topic",
    backstory="Expert researcher with access to web search",
    tools=[web_search_tool],
    llm="gpt-4o"
)

writer = Agent(
    role="Technical Writer",
    goal="Write clear, accurate technical content",
    backstory="Experienced technical writer",
    llm="gpt-4o"
)

# Define tasks
research_task = Task(
    description="Research the latest developments in RAG systems",
    expected_output="Detailed research summary with sources",
    agent=researcher
)

writing_task = Task(
    description="Write a blog post based on the research",
    expected_output="A 1000-word blog post",
    agent=writer,
    context=[research_task]  # Depends on research task
)

# Create and run crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    verbose=True
)

result = crew.kickoff()
```

---

## Interview Angle

**Q: When should you use multi-agent vs. a single agent with more tools?**

A: Use multi-agent when: (1) the task requires genuinely different expertise or system prompts, (2) sub-tasks are independent and can parallelize, (3) you need separation of concerns for reliability. Use a single agent when the task is sequential, the tools overlap, or coordination overhead would exceed the benefit.

**Q: How do agents share state in multi-agent systems?**

A: Three patterns: (1) shared state object (LangGraph approach — all nodes read/write a common state dict), (2) message passing (agents communicate via messages, like AutoGen), (3) blackboard pattern (shared memory space that agents read/write). LangGraph's approach is most common because it's explicit and debuggable.

**Q: What's the main failure mode of multi-agent systems?**

A: Coordination failure. Agents can: (1) loop — A delegates to B, B delegates back to A, (2) lose context — state isn't properly forwarded, (3) produce inconsistent outputs — agents disagree without resolution, (4) cost explosion — too many agents making too many calls.

---

## Common Follow-Up Questions

1. **How do you debug multi-agent systems?**

   Trace every LLM call with full context. Log routing decisions. Use LangSmith or similar observability tools. Add checkpointing so you can replay from any node.

2. **What about streaming in multi-agent?**

   LangGraph supports node-level streaming. You can stream the current agent's output to the user while other agents work in the background.

3. **How do you handle agent failure?**

   Retry with exponential backoff. Route to a fallback agent. Escalate to human. In LangGraph, use try/except in node functions and update state with error information.

4. **Crew AI vs. LangGraph?**

   Crew AI is higher-level (define agents, tasks, and go). LangGraph is lower-level (define nodes, edges, and state explicitly). Use Crew AI for rapid prototyping; use LangGraph for production systems where you need fine-grained control.

5. **How many agents is too many?**

   Rule of thumb: 3-5 agents for most tasks. Beyond that, coordination overhead dominates. If you need more, use hierarchical delegation to group agents into teams.

---

## Common Mistakes

- **Multi-agent for simple tasks**: A single agent with 5 tools often beats 5 agents with 1 tool each. Don't add complexity without justification.
- **No shared state schema**: Agents must agree on state format. Use TypedDict or Pydantic models to enforce consistency.
- **Infinite delegation loops**: Agent A calls Agent B calls Agent A. Always set max delegation depth and detect cycles.
- **Context window overflow**: Each agent gets its own context. Passing full conversation history to every agent wastes tokens. Summarize before handoff.
- **Missing termination conditions**: The supervisor must know when to stop. Always include a FINISH condition and max iteration limits.

---

## Walkthrough

???+ example "Step 1: Sequential Pipeline — Chained Specialists"
    The simplest multi-agent pattern: agents run in order, each agent's output becomes the next agent's input. Example: Researcher → Analyst → Writer → Reviewer. Each agent specializes in one stage and can use different system prompts and tools. The sequential pattern is easy to debug (each stage has a clear input and output) but has no parallelism — total latency is the sum of each agent's latency. The risk: if any agent produces bad output, all downstream agents inherit the error. Use for content generation pipelines, data processing, and any workflow with clear stage boundaries.

??? example "Step 2: Parallel Fan-Out / Fan-In — Concurrent Specialists"
    Multiple agents work on the same input concurrently, and a combiner merges results. Fan-out splits the work; fan-in aggregates. Example: three analyst agents each evaluate a proposal from different perspectives (technical, business, risk), then a synthesizer merges their findings. The key advantage: latency equals the slowest agent, not the sum. The challenge: the combiner must handle potentially conflicting outputs from different agents. Use for debate patterns, ensemble analysis, multi-perspective evaluation, and scenarios where independent viewpoints add value. Combine with structured output schemas so the combiner can parse and merge results reliably.

??? example "Step 3: Hierarchical Delegation — Supervisor with Recursive Sub-Tasks"
    A Supervisor agent decomposes a complex task into subtasks and delegates to Worker agents, potentially recursively (a Worker can further delegate to Sub-Specialists). This mirrors organizational hierarchies. The Supervisor tracks progress, handles subtask dependencies, manages the shared state, and resolves conflicts. Use for software engineering tasks, complex research, and project planning. Critical design decisions: how the Supervisor decides delegation depth (set a max depth of 2–3 to prevent infinite recursion), how state flows between levels (typed state objects via LangGraph), and termination conditions (all subtasks complete or max time exceeded).

??? example "Step 4: Dynamic Routing & Collaborative Patterns"
    Dynamic routing uses a Router agent that inspects each input and selects the best agent on the fly — ideal for customer support (billing → Billing Agent, technical → Tech Support Agent). The Collaborative/Debate pattern has agents argue different positions, and a Judge synthesizes the best answer after N rounds. Both patterns require the router or judge to have a clear decision rubric. Dynamic routing needs a fallback strategy when the router is uncertain; debate patterns need a judge prompt that can handle conflicting evidence. The debate pattern is especially effective for decision-making, code review, and fact-checking where multiple perspectives lead to more robust conclusions.

??? example "Step 5: State Sharing, Failure Modes & Production"
    Three state-sharing patterns: shared state object (LangGraph — all nodes read/write a common TypedDict), message passing (AutoGen — agents communicate via structured messages), and blackboard (shared memory space). LangGraph's approach is most common because it's explicit and debuggable. Common failure modes: infinite delegation loops (always set max delegation depth), context window overflow (summarize before handoff, don't pass full history), cost explosion (3–5 agents maximum, use hierarchical grouping beyond that), and inconsistent outputs (agents disagree without resolution). Production must-haves: max iteration limits, cycle detection, typed state schemas, and per-agent cost tracking.

## Connections

- **Agent Architectures**: Multi-agent orchestration generalizes the Supervisor pattern. ReAct and Plan-and-Execute are single-agent patterns that can be composed into multi-agent systems.
- **Tool Use**: Each agent in a multi-agent system has its own tool palette. Tool registration and calling conventions are shared primitives.
- **Memory & State**: Multi-agent systems require explicit state management. LangGraph's state graph is the standard approach. Long-running multi-agent systems need persistent memory.
- **MCP & A2A**: When agents run as separate services (not just functions in a graph), they need protocols like A2A for communication and MCP for tool access. For inter-system agent communication, see [A2A Deep Dive](a2a-deep-dive.md). For how MCP and A2A compose, see [MCP + A2A Integration](mcp-a2a-integration.md).
- **LangGraph**: The dominant framework for multi-agent orchestration. Understanding its state graph model is essential for interviews.
- **→ [Human-in-the-Loop](human-in-the-loop.md)**: Approval gates, escalation policies, and active learning for scenarios where multi-agent systems need human oversight.
- **→ [Agent Evaluation](../evaluation/agent-evaluation.md)**: Evaluating multi-agent systems adds trajectory and coordination metrics beyond single-agent evaluation.
- **→ [Reasoning RL](../reasoning/reasoning-rl.md)**: RL-trained reasoning models enable individual agents in multi-agent systems to plan and execute complex subtasks autonomously.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In a multi-agent supervisor pattern, what happens if the supervisor node always routes back to the same agent that just finished?", "options": ["The system automatically terminates after 5 iterations", "An infinite delegation loop occurs, wasting tokens and never completing", "The LangGraph runtime raises a compile-time error", "The agent silently returns a default response"], "correct": 1, "explanation": "Without cycle detection or max iteration limits, a supervisor that keeps routing to the same agents creates an infinite loop. Each iteration costs tokens and API calls without making progress. Production systems must implement max delegation depth, cycle detection, and explicit FINISH conditions to prevent this failure mode."}, {"question": "Which multi-agent orchestration pattern is best suited for generating a balanced analysis by having agents argue opposing positions?", "options": ["Sequential pipeline", "Dynamic routing", "Collaborative / debate pattern", "Hierarchical delegation"], "correct": 2, "explanation": "The debate pattern has agents argue different positions (e.g., pro vs. con) over multiple rounds, then a judge agent synthesizes the best answer. This is ideal for decision-making, code review, and fact-checking where considering multiple perspectives leads to more robust conclusions than a single agent&#39;s analysis."}, {"question": "When should you choose a single agent with many tools over a multi-agent system?", "options": ["When you need to reduce latency at all costs", "When the task is sequential, tools overlap between agents, and coordination overhead would exceed the benefit", "When the system must support more than 10 concurrent users", "When you want to use a smaller language model to save costs"], "correct": 1, "explanation": "Multi-agent systems add coordination overhead — state sharing, routing decisions, and inter-agent communication all cost tokens and latency. If the task is sequential, the tools needed overlap between what would be separate agents, or the coordination cost would exceed the benefit of specialization, a single agent with many tools is the better choice."}, {"question": "What are the three patterns for state sharing in multi-agent systems?", "options": ["Centralized, decentralized, and federated", "Shared state object (LangGraph), message passing (AutoGen), and blackboard (shared memory)", "Synchronous, asynchronous, and streaming", "File-based, database-based, and in-memory"], "correct": 1, "explanation": "Three patterns: (1) shared state object — all agents read/write a common typed state (LangGraph), (2) message passing — agents communicate via structured messages (AutoGen), (3) blackboard — shared memory space that agents read/write asynchronously. LangGraph&#39;s shared state is most common because it&#39;s explicit, type-safe, and debuggable."}]'></div>

<div class="flashcard-deck" data-deck-id="multi-agent-orchestration" data-cards='[{"front": "When to use multi-agent over single agent?", "back": "When task needs different expertise, sub-tasks are parallelizable, or separation of concerns is needed."}, {"front": "Main failure mode of multi-agent systems?", "back": "Coordination failure: infinite loops, lost context, inconsistent outputs, cost explosion."}, {"front": "Agent state sharing patterns?", "back": "Shared state object (LangGraph), message passing (AutoGen), or blackboard pattern."}, {"front": "Recommended max number of agents?", "back": "3-5 agents. Beyond that, coordination overhead dominates. Use hierarchical delegation."}, {"front": "What is the debate pattern?", "back": "Agents argue different positions over rounds, judge synthesizes best answer."}, {"front": "How to prevent infinite delegation loops?", "back": "Set max delegation depth, cycle detection, FINISH conditions, and iteration limits."}]'></div>

