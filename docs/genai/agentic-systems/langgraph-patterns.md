---
title: "LangGraph Patterns"
tags:
  - agentic-systems
  - langgraph
  - state-machines
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LangGraph Patterns

## TL;DR

LangGraph turns agent systems from linear chains into stateful graphs with cycles, conditional branching, and persistent state. Three patterns define most LangGraph agents: **state machines** (explicit states with legal transitions), **agent loops** (ReAct-style cycles with tool calls), and **multi-agent orchestration** (supervisor routing between sub-agents). The key primitive is the `StateGraph` — a directed graph where nodes are LLM calls or tool executions, edges define the control flow, and state is a typed dictionary that persists across nodes. LangGraph's killer feature is built-in cycle support: agents can loop, backtrack, and branch without external orchestration. The framework handles the hard parts — serialization, checkpointing, streaming, and human-in-the-loop interrupts — that you'd otherwise build yourself.

**Interview key**: Design a LangGraph state machine, explain when to use cycles vs. DAGs, and discuss state management strategies.

???+ eli5 "🧸 Explain Like I'm 5"
    Most agent code is like a to-do list — you do step 1, then step 2, then you're done. But real agents need to go in circles: maybe step 2 tells you to go back to step 1 because the answer wasn't good enough. LangGraph is a magic whiteboard where you draw circles and arrows. The agent follows the arrows: if the answer is bad, follow the arrow back to the "fix it" circle. If it's good, follow the arrow to "done." The whiteboard remembers everything.

---

## Intuition — The Assembly Line Analogy

Think of a factory assembly line with rework loops. A car moves through stations: weld body → paint → install engine → test. If the test finds a problem, the car goes back to the repair station, not back to welding. Some cars go to the "premium trim" branch, others to "standard."

LangGraph lets you build these loops and branches explicitly. Each station is a **node**. The conveyor belt is the **edge**. The car's status board (paint color, engine type, test results) is the **state**. The routing logic — "if test fails, go to repair; if premium trim, go to upgrade station" — is the **conditional edge**.

```mermaid
flowchart TD
    subgraph LangGraph["LangGraph State Machine"]
        A[Node: Analyze] -->|Edge| B[Node: Execute]
        B -->|Conditional Edge| C{Check Quality}
        C -->|"score > 0.8"| D[Node: Done]
        C -->|"score ≤ 0.8"| E[Node: Revise]
        E -->|Loop back| B
    end

    State[Typed State<br/>Dict[str, Any]] --> A
    State --> B
    State --> C
    State --> D
    State --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Core Primitives

| Primitive | Description | Example |
|---|---|---|
| `StateGraph` | The graph container. Define nodes, edges, and state schema. | `graph = StateGraph(AgentState)` |
| `Node` | A function that takes state and returns state. LLM call, tool exec, or logic. | `def call_llm(state): return {...}` |
| `Edge` | Directed connection between nodes. | `graph.add_edge("analyze", "execute")` |
| `ConditionalEdge` | Edge with a routing function. | `graph.add_conditional_edges("check", router_fn)` |
| `State` | Typed dictionary persisted across nodes. | `class AgentState(TypedDict): messages: list` |

### 2. Building a ReAct Agent in LangGraph

```python
from typing import TypedDict, List, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: List[dict]
    next_action: str

def call_model(state: AgentState) -> AgentState:
    """Node: Call the LLM with current messages."""
    response = llm.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Conditional edge: check if we need more tool calls."""
    last = state["messages"][-1]
    if last.get("tool_calls"):
        return "tools"
    return "end"

def call_tool(state: AgentState) -> AgentState:
    """Node: Execute tool calls from the last message."""
    # Execute tools and return results
    return {"messages": state["messages"] + tool_results}

# Build the graph
builder = StateGraph(AgentState)
builder.add_node("model", call_model)
builder.add_node("tools", call_tool)
builder.set_entry_point("model")
builder.add_conditional_edges("model", should_continue, {
    "tools": "tools",
    "end": END,
})
builder.add_edge("tools", "model")

graph = builder.compile()
```

### 3. Conditional Edge Patterns

Conditional edges are LangGraph's most powerful feature. Three common patterns:

```python
# Pattern 1: Quality gate
def quality_gate(state: AgentState) -> Literal["accept", "revise", "escalate"]:
    score = evaluate_quality(state["output"])
    if score > 0.8: return "accept"
    if state["attempts"] < 3: return "revise"
    return "escalate"

# Pattern 2: Intent routing
def intent_router(state: AgentState) -> Literal["research", "code", "general"]:
    intent = classify_intent(state["user_input"])
    return intent

# Pattern 3: Supervisor delegation
def supervisor_router(state: AgentState) -> Literal["agent_a", "agent_b", "synthesize"]:
    # Route to the best sub-agent based on task requirements
    return pick_agent(state["task"])
```

### 4. State Management

State in LangGraph is a typed `TypedDict` that flows through every node. Key patterns:

- **Reducer functions**: LET / ADD / REPLACE semantics for merging state updates. `add_messages` appends; custom reducers can implement overwrite, merge, or conditional update.
- **Checkpointing**: LangGraph automatically saves state snapshots at each step. Enables pause/resume, human-in-the-loop interrupts, and debugging.
- **Streaming**: Nodes can stream their output token-by-token. Useful for real-time UX.

```python
from langgraph.graph.message import add_messages

class ResearchState(TypedDict):
    messages: List[dict]  # Uses add_messages reducer by default
    artifacts: List[str]  # Custom reducer can be added
    status: str           # Simple overwrite (default)
    attempts: int         # Increment via custom reducer
```

### 5. Multi-Agent Graphs

LangGraph can express multi-agent patterns natively — each node is an agent, each edge is a handoff.

```mermaid
flowchart LR
    S[Supervisor] -->|route| A[Research Agent]
    S -->|route| B[Coding Agent]
    S -->|route| C[Review Agent]
    A --> S
    B --> S
    C --> S
    S -->|all done| O[Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The Supervisor calls each sub-agent and receives results back. The graph loops until the Supervisor signals `END`.

---

## Code Implementation

### Complete LangGraph Agent with Quality Loop

```python
from typing import TypedDict, List, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

class AgentState(TypedDict):
    messages: Annotated[List[dict], add_messages]
    quality_score: float
    attempts: int
    max_attempts: int

def generate(state: AgentState) -> AgentState:
    """Generate a response using the LLM."""
    from openai import OpenAI
    client = OpenAI()

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=state["messages"],
    )
    content = resp.choices[0].message.content

    return {
        "messages": [{"role": "assistant", "content": content}],
        "attempts": state["attempts"] + 1,
    }

def evaluate(state: AgentState) -> AgentState:
    """Evaluate the quality of the generated response."""
    from openai import OpenAI
    client = OpenAI()

    last = state["messages"][-1]["content"]
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"Score this response 0.0-1.0 for quality: {last}",
        }],
    )
    score = float(resp.choices[0].message.content.strip())
    return {"quality_score": score}

def quality_router(state: AgentState) -> Literal["improve", "finalize"]:
    """Route based on quality score and attempt count."""
    if state["quality_score"] > 0.8:
        return "finalize"
    if state["attempts"] >= state["max_attempts"]:
        return "finalize"  # Out of attempts
    return "improve"

def improve(state: AgentState) -> AgentState:
    """Improve the response based on feedback."""
    feedback = f"Previous score: {state['quality_score']}. Please improve:"
    return {
        "messages": [{"role": "user", "content": feedback}],
    }

# Build the graph
builder = StateGraph(AgentState)

builder.add_node("generate", generate)
builder.add_node("evaluate", evaluate)
builder.add_node("improve", improve)

builder.set_entry_point("generate")
builder.add_edge("generate", "evaluate")
builder.add_conditional_edges(
    "evaluate",
    quality_router,
    {
        "improve": "improve",
        "finalize": END,
    },
)
builder.add_edge("improve", "generate")

# Add checkpointing for pause/resume
checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# Run the agent
config = {"configurable": {"thread_id": "session_1"}}
result = graph.invoke(
    {
        "messages": [{"role": "user", "content": "Write a Python function for binary search"}],
        "quality_score": 0.0,
        "attempts": 0,
        "max_attempts": 3,
    },
    config,
)
print(result["messages"][-1]["content"])
```

### State Machine Agent with Explicit States

```python
from enum import Enum

class AgentPhase(Enum):
    COLLECT_INFO = "collect_info"
    ANALYZE = "analyze"
    DRAFT = "draft"
    REVIEW = "review"
    COMPLETE = "complete"

class StateMachineState(TypedDict):
    phase: AgentPhase
    collected_data: dict
    analysis: str
    draft: str
    feedback: str

def collect_info(state: StateMachineState) -> StateMachineState:
    data = gather_information()
    return {"phase": AgentPhase.ANALYZE, "collected_data": data}

def analyze(state: StateMachineState) -> StateMachineState:
    analysis = perform_analysis(state["collected_data"])
    return {"phase": AgentPhase.DRAFT, "analysis": analysis}

def draft(state: StateMachineState) -> StateMachineState:
    draft_text = write_draft(state["analysis"])
    return {"phase": AgentPhase.REVIEW, "draft": draft_text}

def review(state: StateMachineState) -> StateMachineState:
    if needs_revision(state["draft"]):
        return {"phase": AgentPhase.ANALYZE, "feedback": "Revise analysis"}
    return {"phase": AgentPhase.COMPLETE}

builder = StateGraph(StateMachineState)
builder.add_node("collect_info", collect_info)
builder.add_node("analyze", analyze)
builder.add_node("draft", draft)
builder.add_node("review", review)
builder.add_edge("collect_info", "analyze")
builder.add_edge("analyze", "draft")
builder.add_edge("draft", "review")
builder.add_conditional_edges("review", lambda s: s["phase"].value)
```

---

## Interview Angle

Interviewers ask about LangGraph patterns to test whether you understand stateful graph-based agent architectures.

!!! info "What Interviewers Want to Hear"
    - **State is the graph**: Every node reads and writes state. The graph structure defines possible state transitions.
    - **Cycles are the feature**: Unlike DAGs (which terminate), cycles enable self-correction and multi-turn tool use. LangGraph handles cycle termination via conditional edges.
    - **Checkpointing enables production features**: Interrupts, human-in-the-loop, debugging, and exactly-once execution come from the checkpoint system.

**Common question phrasings:**

1. "Design a LangGraph agent that writes code, tests it, and fixes bugs iteratively."
2. "When would you use a LangGraph cycle vs. a linear DAG?"
3. "How does LangGraph handle state persistence across nodes? Design the state schema for a multi-turn research agent."
4. "What happens if a node in a LangGraph cycle produces invalid state? How do you handle this?"
5. "Design a supervisor agent in LangGraph that delegates to three sub-agents and synthesizes results."
6. "Compare LangGraph's approach to agent orchestration with Semantic Kernel's or AutoGen's."
7. "How would you implement human-in-the-loop interrupts in a LangGraph agent?"
8. "Your LangGraph agent is stuck in an infinite cycle. Diagnose and fix the graph design."

## Common Mistakes

- **State mutation without reducers**: Multiple nodes try to set the same key in state. Use reducer functions (ADD, LET, custom) to define how concurrent writes merge.
- **Cycles without termination**: A cycle that revisits the same node but has no conditional edge to exit creates an infinite loop. Always include a `max_iterations` check in the routing function.
- **No error handling nodes**: A node raises an exception and the graph crashes. Add a fallback node that resets or degrades gracefully.
- **State schema too loose**: Using `Dict[str, Any]` means no type safety. Define a typed `AgentState` with explicit fields for each piece of state.
- **Forgetting to compile**: LangGraph graphs must be `compile()`d before `invoke()`. The compiler validates edges and raises errors for dangling references.

## Connections

- **Prerequisite:** [Agent Architectures](agent-architectures.md) — LangGraph implements all four agent patterns (ReAct, Plan-and-Execute, Supervisor, Deep Agent) as graphs.
- **Related:** [Deterministic Workflows](deterministic-workflows.md) — LangGraph can express DAG workflows as a subset of its graph model.
- **Related:** [Multi-Agent Orchestration](multi-agent-orchestration.md) — LangGraph is the recommended framework for multi-agent patterns.
- **Next:** [Agent Framework Comparison](agent-framework-comparison.md) — Compare LangGraph to AutoGen, CrewAI, and other frameworks.
- **Docs:** [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key innovation of LangGraph compared to earlier agent frameworks?", "options": ["It is faster than any other framework", "It supports stateful graphs with cycles, conditional edges, and persistent state — enabling loops and branching that linear chains cannot express", "It doesn&#39;t need an LLM to run", "It only works with OpenAI models"], "correct": 1, "explanation": "Earlier agent frameworks (LangChain chains, Semantic Kernel pipelines) are linear DAGs — input flows in one end, output comes out the other. LangGraph supports cycles: the agent can revisit nodes, backtrack, and branch. This is essential for self-correcting agents, multi-turn tool use, and iterative refinement."}, {"question": "What are conditional edges used for in LangGraph?", "options": ["To conditionally compile the graph based on the model provider", "To route execution to different nodes based on a function of the current state", "To add conditions to the state schema", "To conditionally run the graph at different speeds"], "correct": 1, "explanation": "Conditional edges have a routing function that evaluates the current state and returns which node to go to next. This enables quality gates (accept/revise), intent routing (research/code/general), and supervisor delegation (route to sub-agent A or B)."}, {"question": "What problem do reducer functions solve in LangGraph?", "options": ["They reduce the size of the state dictionary", "They define how concurrent or sequential state updates to the same key are merged (e.g., append vs. overwrite)", "They reduce the number of graph nodes", "They reduce token usage by compressing state"], "correct": 1, "explanation": "When multiple nodes write to the same state key, the reducer determines the merge behavior. The add_messages reducer appends new messages to the list. Custom reducers can merge dictionaries, take the max of values, or apply conditional logic. Without reducers, the last write wins silently."}, {"question": "What is the purpose of LangGraph&#39;s checkpointing system?", "options": ["To save money by reducing API calls", "To enable pause/resume, human-in-the-loop interrupts, debugging, and exactly-once execution semantics", "To check whether the graph compiles correctly", "To check the quality of agent outputs"], "correct": 1, "explanation": "Checkpointing saves the full state after every node execution. This enables: (1) pausing execution for human approval and resuming, (2) replaying execution for debugging, (3) exactly-once execution (recovering from crashes without duplication). The MemorySaver stores checkpoints in memory; other savers persist to disk or database."}, {"question": "What happens if you create a cycle in a LangGraph without a conditional edge that can reach END?", "options": ["The graph fails to compile", "The agent runs forever in an infinite loop", "LangGraph automatically limits cycles to 10 iterations", "The cycle is ignored and the graph runs linearly"], "correct": 1, "explanation": "A cycle without a termination condition creates an infinite loop. The agent revisits the same nodes forever. Always include a conditional edge that checks a counter (state[&#39;attempts&#39;]), quality threshold, or time limit and routes to END. LangGraph does not automatically cap iterations — you must build the cap into your routing function."}]'></div>
