---
title: Agent Architectures
tags:
  - genai
  - agentic-systems
  - agent-architectures
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Agent Architectures

## TL;DR

Pick the wrong agent architecture and your system will be too slow, too expensive, or too unreliable for the task. Four canonical patterns exist — **ReAct** (interleaved reasoning and action), **Plan-and-Execute** (upfront plan then execute steps), **Supervisor** (delegation to sub-agents), and **Deep Agent** (autonomous long-running loops with self-reflection) — and each trades off latency, cost, reliability, and task complexity differently. No single pattern dominates; matching the architecture to the problem is the real skill.

**Interview key**: Explain when to use each pattern, draw their architectures, and discuss failure modes.

???+ eli5 "🧸 Explain Like I'm 5"
    Four agent patterns with real tradeoffs. **(1) ReAct** — 5-10 think-act cycles, ~$0.02 per query, 3-8 sec latency. Example: "Search for Python bug → Found StackOverflow post → Read it → Try fix → Run test → Still fails → Search different keywords → ..." Fast loops, but can spiral (spent 20 cycles on wrong path). **(2) Plan-and-Execute** — Upfront plan (1 LLM call, $0.01) → execute 5 steps → done. Recipe-style: "Step 1: download data. Step 2: clean. Step 3: train model." Efficient (no replanning waste), but brittle if step 2 fails (no Plan B). **(3) Supervisor** — Split task into 3-5 subtasks, route to specialized sub-agents. "Code agent writes function → Test agent runs pytest → Deploy agent pushes to prod." Parallel work (all 3 agents run simultaneously), but coordination overhead ($0.05-0.10). **(4) Deep Agent** — Run for 2-24 hours, 100+ cycles, self-reflect. "Try approach A (failed) → learn why → try B (partial success) → refine → try C (works!)." Autonomous but expensive ($5-50 per task). Choose by: task predictability (ReAct for dynamic, Plan-and-Execute for scripted), budget (ReAct cheapest, Deep Agent priciest), and failure tolerance (Supervisor has redundancy, ReAct can loop forever).

---

## Intuition — The Chef Analogy

Think of different ways to run a kitchen:

- **ReAct** is a line cook who thinks out loud: "I need to sear the steak... check the pan... it's hot enough... add oil... now sear." Each thought is followed by an action, and each observation informs the next thought.

- **Plan-and-Execute** is a head chef who writes the full menu plan first, then delegates each dish to be cooked in sequence. The plan is fixed; execution follows it step by step.

- **Supervisor** is an executive chef who doesn't cook directly — they assign tasks to sous-chefs (specialist agents) and coordinate the final plating.

- **Deep Agent** is a chef doing R&D: they try a recipe, taste it, reflect on what's wrong, adjust, retry, and iterate over hours until the dish is right. Long-running, self-correcting, autonomous.

---

=== "ReAct"

    **Pattern:** Think → Act → Observe — alternating reasoning, tool use, and observation

    The original agent pattern. The model alternates between thought, action, and observation until the task is complete.

    ```text
    Thought: I need to find the population of France.
    Action: search("population of France 2024")
    Observation: 68.17 million (2024 estimate)
    Thought: I have the answer now.
    Action: finish("The population of France is approximately 68.17 million.")
    ```

    - **Cost:** ~$0.02 per query, 5-10 cycles
    - **Latency:** 3-8 sec
    - **Best for:** Simple to moderate tasks, single-domain problems, interpretability needed
    - **Limitation:** No global plan — can loop, waste steps, miss coordination

=== "Plan-and-Execute"

    **Pattern:** Plan all → Execute step → Replan → Continue

    Separates planning from execution. A planner generates a full plan, then an executor runs each step with optional replanning after each.

    ```mermaid
    flowchart TD
        U[User Query] --> P[Planner LLM]
        P --> E1["Executor: Step 1"]
        E1 --> R1{Replanner}
        R1 --> E2["Executor: Step 2"]
        R2 --> E3["Executor: Step 3"]
        E3 --> F[Final Answer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    - **Cost:** ~$0.01 (plan) + execution
    - **Best for:** Complex multi-step tasks, explicit planning visibility, dependent steps
    - **Limitation:** Upfront plan can be wrong; bad plan cascades; over/under-specification

=== "Supervisor"

    **Pattern:** Route → Sub-agents → Synthesize — top-level coordinator delegates to specialists

    The supervisor decides routing, handles handoffs, and synthesizes results from specialist sub-agents with their own tools and expertise.

    ```mermaid
    flowchart TD
        U[User Query] --> S[Supervisor Agent]
        S --> A1[Research Agent]
        S --> A2[Code Agent]
        S --> A3[Writer Agent]
        A1 --> S
        A2 --> S
        A3 --> S
        S --> F[Final Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    - **Cost:** ~$0.05-0.10 (coordination overhead)
    - **Best for:** Diverse expertise needed, independent sub-tasks, separation of concerns
    - **Limitation:** Supervisor bottleneck; routing errors compound; coordination overhead grows with agent count

=== "When to Choose"

    **Deep Agent** (Autonomous Loop) — long-running agent with self-reflection and memory:

    - **Cost:** $5-50 per task (100+ cycles)
    - **Best for:** Research tasks, open-ended problems, code gen with testing, quality > speed
    - **Limitation:** Expensive, unpredictable runtime, hard to debug

    **Architecture comparison:**

    ```mermaid
    flowchart LR
        subgraph ReAct
            R1[Think] --> R2[Act] --> R3[Observe] --> R1
        end
        subgraph PlanExecute
            P1[Plan All] --> P2[Exec 1] --> P3[Exec 2] --> P4[Exec 3]
        end
        subgraph Supervisor
            S1[Route] --> S2[Agent A] --> S4[Synthesize]
            S1 --> S3[Agent B] --> S4
        end
        subgraph DeepAgent
            D1[Plan] --> D2[Execute] --> D3[Reflect]
            D3 --> D1
            D3 --> D4[Deliver]
        end

linkStyle default stroke:#888,stroke-width:1.5px;
```

    | Scenario | Recommended |
    |----------|------------|
    | Simple, single-domain | ReAct |
    | Multi-step, predictable | Plan-and-Execute |
    | Diverse expertise needed | Supervisor |
    | Open-ended, long-running | Deep Agent |

```mermaid
flowchart LR
    subgraph ReAct
        R1[Think] --> R2[Act] --> R3[Observe] --> R1
    end

    subgraph PlanExecute
        P1[Plan All] --> P2[Exec 1] --> P3[Exec 2] --> P4[Exec 3]
        P3 -.->|Replan| P1
    end

    subgraph Supervisor
        S1[Route] --> S2[Agent A]
        S1 --> S3[Agent B]
        S2 --> S4[Synthesize]
        S3 --> S4
    end

    subgraph DeepAgent
        D1[Plan] --> D2[Execute]
        D2 --> D3[Reflect]
        D3 -->|Improve| D1
        D3 -->|Done| D4[Deliver]
        D5[Memory] <--> D2
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Code Implementation

### ReAct Agent (LangChain)

```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain import hub

llm = ChatOpenAI(model="gpt-4o")

tools = [
    Tool(name="Search", func=lambda q: "search results...", description="Search the web"),
    Tool(name="Calculator", func=lambda q: str(eval(q)), description="Evaluate math"),
]

prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=5)

result = executor.invoke({"input": "What is the square root of the US population?"})
```

### Plan-and-Execute (LangGraph)

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

class PlanState(TypedDict):
    input: str
    plan: List[str]
    current_step: int
    results: List[str]
    output: str

def planner(state: PlanState) -> PlanState:
    # LLM generates a plan
    plan = ["Research population data", "Find square root", "Format answer"]
    return {**state, "plan": plan, "current_step": 0, "results": []}

def executor(state: PlanState) -> PlanState:
    step = state["plan"][state["current_step"]]
    # Execute step with LLM + tools
    result = f"Result for: {step}"
    return {
        **state,
        "results": state["results"] + [result],
        "current_step": state["current_step"] + 1
    }

def should_continue(state: PlanState) -> str:
    if state["current_step"] >= len(state["plan"]):
        return "finish"
    return "execute"

def finish(state: PlanState) -> PlanState:
    return {**state, "output": " | ".join(state["results"])}

graph = StateGraph(PlanState)
graph.add_node("planner", planner)
graph.add_node("executor", executor)
graph.add_node("finish", finish)
graph.set_entry_point("planner")
graph.add_edge("planner", "executor")
graph.add_conditional_edges("executor", should_continue, {
    "execute": "executor",
    "finish": "finish"
})
graph.add_edge("finish", END)

app = graph.compile()
result = app.invoke({"input": "What is the square root of the US population?"})
```

### Supervisor Pattern

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

class SupervisorState(TypedDict):
    messages: list
    next_agent: str
    results: dict

def supervisor(state: SupervisorState) -> SupervisorState:
    # LLM decides which agent to route to
    last_msg = state["messages"][-1]["content"]
    if "code" in last_msg.lower():
        return {**state, "next_agent": "coder"}
    return {**state, "next_agent": "researcher"}

def researcher(state: SupervisorState) -> SupervisorState:
    # Research agent logic
    return {**state, "results": {**state["results"], "research": "findings"}}

def coder(state: SupervisorState) -> SupervisorState:
    # Code agent logic
    return {**state, "results": {**state["results"], "code": "solution"}}

def route(state: SupervisorState) -> Literal["researcher", "coder", "__end__"]:
    return state.get("next_agent", "__end__")

graph = StateGraph(SupervisorState)
graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("coder", coder)
graph.set_entry_point("supervisor")
graph.add_conditional_edges("supervisor", route)
graph.add_edge("researcher", END)
graph.add_edge("coder", END)

app = graph.compile()
```

---

## Interview Angle

**Q: When would you choose ReAct over Plan-and-Execute?**

A: ReAct for simple, linear tasks where the path is clear. Plan-and-Execute for complex tasks with dependencies where you need to reason about the overall strategy before acting. ReAct is cheaper (fewer LLM calls for simple tasks) but can wander on complex ones.

**Q: What's the biggest failure mode of each pattern?**

A: ReAct — gets stuck in loops, wastes steps. Plan-and-Execute — bad initial plan cascades through all steps. Supervisor — routing errors and coordination overhead. Deep Agent — unbounded cost and time, can go off-track.

**Q: How do you add guardrails to a Deep Agent?**

A: Max iteration limits, cost budgets, time limits, human-in-the-loop checkpoints, output quality validators, and structured self-reflection prompts that force the agent to evaluate progress against specific criteria.

---

## Common Follow-Up Questions

1. **How does LangGraph implement these patterns?**

   LangGraph uses a stateful graph where nodes are functions (often LLM calls) and edges are conditional routing. The graph passes state through, and any node can modify it.

2. **Can you combine patterns?**

   Yes, and you should. A Supervisor might delegate to agents that internally use ReAct. A Plan-and-Execute executor might be a Deep Agent for complex sub-tasks.

3. **What about streaming?**

   Each pattern can stream intermediate results. LangGraph supports streaming at any node boundary, so you can show the user the current step, thought, or agent output in real-time.

4. **How do you evaluate agent architectures?**

   Task completion rate, average steps to completion, cost per task, latency, and human preference in A/B tests. LMSYS Chatbot Arena style evaluation is emerging for agents.

5. **What's the role of the system prompt?**

   Critical. It defines the agent's persona, available tools, behavioral constraints, and output format. A bad system prompt causes more failures than a bad architecture choice.

---

## Common Mistakes

- **Over-engineering**: Using a Supervisor for a task that ReAct handles fine. Simpler architectures are cheaper, faster, and easier to debug.
- **No max iterations**: Agents can loop forever. Always set `max_iterations` or `max_execution_time`.
- **Ignoring state management**: In Plan-and-Execute, if the executor modifies shared state incorrectly, subsequent steps fail. Use typed state schemas.
- **Routing with keywords instead of LLM**: Keyword-based routing in Supervisors is brittle. Use the LLM to classify intent.
- **No error recovery**: If a sub-agent fails, the Supervisor should have a fallback strategy (retry, alternative agent, or human escalation).

---

## Walkthrough

???+ example "Step 1: ReAct — Interleaved Reasoning and Action"
    The original agent pattern alternates between Thought (reasoning about what to do), Action (calling a tool), and Observation (receiving the result). This loop continues until the task is complete. ReAct is cheap (~$0.02 per query), fast (3–8 sec latency), and highly interpretable — the chain of thought is visible. Use ReAct for simple to moderate tasks where the path is clear. Limitations: no global plan, can get stuck in loops or waste steps on irrelevant explorations. Always set `max_iterations` (5–10) to bound cost. The pattern is ideal for single-domain problems like customer support or data retrieval.

??? example "Step 2: Plan-and-Execute — Upfront Planning Then Execution"
    Separates planning from execution. A Planner LLM generates a full plan (list of steps), an Executor runs each step (potentially using ReAct internally), and a Replanner revises the remaining plan after each step. This recipe-style approach is efficient (no replanning waste on straightforward tasks) but brittle — a bad initial plan cascades through all steps. Use Plan-and-Execute for complex multi-step tasks with dependencies, where you need explicit planning visibility. The cost is typically 1 planner call + n executor calls. Over-specification is a risk (too many unnecessary steps) — tune the planner prompt to prefer concise plans.

??? example "Step 3: Supervisor — Delegation to Sub-Agents"
    A top-level Supervisor agent does not act directly — it routes tasks to specialist sub-agents (Researcher, Coder, Writer, etc.), each with its own tools, system prompt, and expertise. The Supervisor handles handoffs and synthesizes results. This pattern enables parallel work: all sub-agents can run simultaneously. Use Supervisor when the task requires diverse expertise and sub-tasks are independent. Limitations: the Supervisor becomes a bottleneck, routing errors compound, and coordination overhead grows with agent count (3–5 agents is the sweet spot). The routing decision should use LLM-based classification, not brittle keyword matching.

??? example "Step 4: Deep Agent — Autonomous Long-Running Loops"
    A Deep Agent runs for 2–24 hours with 100+ cycles, using self-reflection, long-term memory, and iterative improvement. It evaluates its own output quality, retries and refines over multiple passes, and can discover new approaches without human prompting. The architecture: initial plan → execute → observe → self-reflect → revise plan or explore alternatives. Use for research tasks, open-ended problems, code generation with testing, and scenarios where quality matters more than speed. Expensive ($5–50 per task), unpredictable runtime, and risks going off-track without guardrails. Essential guardrails: max iterations, cost budgets, time limits, and human-in-the-loop checkpoints.

??? example "Step 5: Architecture Selection Guide — Matching Pattern to Problem"
    No single pattern dominates. Choose based on task predictability (ReAct for dynamic, Plan-and-Execute for scripted), budget (ReAct cheapest at ~$0.02, Deep Agent priciest at $5–50), and failure tolerance (Supervisor has redundancy, ReAct can loop forever). For simple linear tasks: ReAct. For complex multi-step: Plan-and-Execute. For diverse expertise needs: Supervisor. For open-ended research: Deep Agent. Combine patterns in production — a Supervisor might delegate to agents that internally use ReAct, and a Plan-and-Execute executor might be a Deep Agent for complex sub-tasks. Always start simple and add complexity only when measurements show it's needed.

## Connections

- **Tool Use**: All agent architectures use tool use as the primitive for taking actions. The architecture determines *when* and *which* tools to call.
- **Multi-Agent Orchestration**: Supervisor and Deep Agent patterns are specific instances of multi-agent orchestration. Multi-agent systems generalize these into frameworks like LangGraph.
- **Memory & State**: Deep Agents especially depend on memory to maintain context across long execution spans. Plan-and-Execute needs state to track plan progress.
- **MCP & A2A**: When agents communicate across processes or organizations, they use protocols like MCP (tool access) and A2A (agent-to-agent messaging). See [MCP Deep Dive](mcp-deep-dive.md), [A2A Deep Dive](a2a-deep-dive.md), and [MCP + A2A Integration](mcp-a2a-integration.md) for comprehensive coverage.
- **ReAct paper**: Yao et al., 2022 — "ReAct: Synergizing Reasoning and Acting in Language Models." The foundational paper for agent architectures.
- **→ [Reflection & Self-Critique Patterns](reflection-patterns.md)**: Deep Agents use reflection as their self-correction mechanism. Distinct single-agent patterns for generation-critique loops.
- **→ [Deterministic Workflows](deterministic-workflows.md)**: State machines and DAG-based agents as an alternative to fully autonomous architectures. When NOT to use autonomy.
- **→ [Agent Safety & Guardrails](agent-safety-guardrails.md)**: Budget controls, permission systems, and sandboxing that protect agent architectures in production.
- **Company interview relevance**: Agentic AI system design is increasingly tested at [Google](../../company-guides/google.md) (Agentspace), [Microsoft](../../company-guides/microsoft.md) (Foundry Agent Service), and [Amazon](../../company-guides/amazon.md) (Bedrock AgentCore). See each guide for company-specific agent design prompts.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core loop pattern in a ReAct agent?", "options": ["Plan, Execute, Deliver", "Think, Act, Observe, repeated until task complete", "Route, Delegate, Synthesize", "Generate, Evaluate, Refine"], "correct": 1, "explanation": "ReAct alternates between Thought (reasoning about what to do), Action (calling a tool or taking an action), and Observation (receiving the result). This loop continues until the task is complete. It provides interpretability since the reasoning chain is visible."}, {"question": "What is the primary limitation of the Plan-and-Execute architecture?", "options": ["It cannot use tools during execution", "A bad initial plan cascades through all subsequent steps", "It requires a supervisor agent to coordinate", "It is more expensive than the Supervisor pattern"], "correct": 1, "explanation": "Plan-and-Execute generates a full plan upfront, and if that initial plan is flawed, all subsequent steps inherit the error. A replanner can mitigate this, but it adds latency. The planner may also over-specify or under-specify steps, leading to suboptimal execution."}, {"question": "In the Supervisor architecture, what is the supervisor agent&#39;s role?", "options": ["It executes all tasks directly using its own tools", "It routes tasks to specialist sub-agents and synthesizes their results", "It monitors sub-agents and intervenes only when they fail", "It generates the plan that sub-agents follow"], "correct": 1, "explanation": "The Supervisor does not act directly on tasks. It routes incoming requests to the appropriate specialist sub-agent (researcher, coder, writer, etc.), collects their outputs, and synthesizes a final response. Each sub-agent has its own tools, system prompt, and expertise domain."}, {"question": "What guardrails should be applied to a Deep Agent to prevent unbounded cost and time?", "options": ["No guardrails needed since Deep Agents are self-correcting", "Max iteration limits, cost budgets, time limits, and human-in-the-loop checkpoints", "Use a smaller, cheaper LLM", "Restrict the agent to a single LLM call"], "correct": 1, "explanation": "Deep Agents can run indefinitely if not constrained. Essential guardrails include max iteration limits (stop after N loops), cost budgets (kill when token spend exceeds threshold), time limits (max execution duration), human-in-the-loop checkpoints (pause for approval at key decisions), and output quality validators."}]'></div>

<div class="flashcard-deck" data-deck-id="agent-architectures" data-cards='[{"front": "What is the ReAct loop pattern?", "back": "Alternating Thought, Action, and Observation repeated until task complete."}, {"front": "Primary limitation of Plan-and-Execute?", "back": "Bad initial plan cascades through all steps. Replanning mitigates but adds latency."}, {"front": "What is the Supervisor agent role?", "back": "Routes tasks to specialist sub-agents and synthesizes results. Does not act directly."}, {"front": "What guardrails for Deep Agents?", "back": "Max iterations, cost budgets, time limits, human-in-the-loop, and quality validators."}, {"front": "ReAct biggest failure mode?", "back": "Can get stuck in loops, waste steps on irrelevant explorations, or fail on multi-step tasks."}, {"front": "How does Supervisor become a bottleneck?", "back": "All routing and synthesis goes through it. Errors compound and overhead grows with agent count."}]'></div>

