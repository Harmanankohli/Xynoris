---
title: "Plan-and-Execute Agents"
tags:
  - agentic-systems
  - reasoning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Plan-and-Execute Agents

## TL;DR

A plan-and-execute agent separates strategic thinking from tactical doing. A Planner decomposes the task into a step-by-step plan (a list of high-level instructions), then an Executor runs each step — possibly using ReAct internally — and a Replanner revises remaining steps after each execution. This beats pure ReAct on complex multi-step tasks because the agent commits to a roadmap instead of improvising every action. The trade-off: planning costs one extra LLM call upfront, and a bad plan cascades failure through every downstream step. Use it when tasks have clear dependencies and the cost of replanning is lower than the cost of aimless ReAct loops.

**Interview key**: Compare plan-and-execute to ReAct (upfront plan vs. interleaved reasoning), explain ReWOO's efficiency gains, and discuss when replanning pays off.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine baking a cake. ReAct is deciding what to do next after each step: "The eggs are in the bowl... now I need flour... let me check the recipe again... okay, flour is in." Plan-and-Execute is writing the full recipe on a card before you start: "Step 1: mix dry ingredients. Step 2: add wet ingredients. Step 3: bake at 350°F." Then you follow the card. If Step 2 goes wrong, you re-write the rest of the card. The recipe card costs one extra minute to write, but saves you from wandering around the kitchen deciding each step.

---

## Intuition — The Architect and Builder Analogy

Think of building a house. An **architect** (the Planner) draws up blueprints first — foundation, framing, roofing, plumbing, electrical. Each phase is planned with dependencies. Then the **builder** (the Executor) follows the blueprints. When unexpected issues arise — the soil is unstable, a wall is load-bearing — the architect revises the remaining plans before the builder continues.

Pure ReAct is like having the builder decide each step on the fly: "I'll pour the foundation... now I guess I'll frame the walls... wait, should I have done plumbing first?" It's flexible but wasteful. Plan-and-Execute forces the upfront thinking that prevents costly backtracking.

```mermaid
flowchart LR
    subgraph Planner
        P1["Analyze task"]
        P2["Generate plan<br/>[step1, step2, ...]"]
    end
    subgraph Executor
        E1["Execute step i"]
        E2["Return result"]
    end
    subgraph Replanner
        R1["Review result"]
        R2["Revise remaining plan"]
    end
    P1 --> P2 --> E1 --> E2 --> R1 --> R2 --> E1
    R2 -.->|"if complete"| F["Final output"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. The Planner — Decompose the Task

The Planner receives the user's request and generates a structured plan. Three common plan representations:

| Representation | Format | Best For |
|---|---|---|
| **List of steps** | `["step1", "step2", ...]` | Simple sequential tasks |
| **DAG** | Directed acyclic graph of dependencies | Tasks with parallel subtasks |
| **JSON plan** | `{"steps": [...], "dependencies": {...}}` | Complex plans with conditionals |

The Planner must decide granularity — too coarse and each step is still complex; too fine-grained and you waste tokens on plan churn. A good heuristic: plan at the level of tool calls or sub-tasks that take 1–3 ReAct cycles each.

### 2. The Executor — Carry Out Each Step

Each step is dispatched to an Executor. The Executor can be:

- A **direct tool call** (for simple steps like "look up the weather")
- A **ReAct loop** (for steps requiring reasoning and intermediate tool use)
- A **sub-agent** (for steps requiring specialized expertise)

The Executor returns a structured result: `{"step": 2, "status": "success", "output": "...", "artifacts": {...}}`.

### 3. The Replanner — Adapt When Reality Deviates

After each step, the Replanner reviews the result and decides:
- **Continue** — plan holds, execute next step
- **Revise** — modify remaining steps based on new information
- **Replan** — the current plan is wrong; regenerate from scratch
- **Early exit** — the answer is already available; skip remaining steps

This is the key advantage over static planning. ReWOO (Reasoning WithOut Observation) showed that separating planning from execution and using placeholder variables for intermediate results reduces token waste significantly.

### 4. ReWOO — Efficiency Through Variable Binding

ReWOO (Xu et al., 2024) introduces a key optimization: the Planner generates steps with **variable placeholders** for intermediate results, so the Executor doesn't need to replan as often.

```text
Plan:
  Step 1: Search weather for city X → #weather_result
  Step 2: Get flights to city X → #flight_result
  Step 3: Combine #weather_result and #flight_result into travel recommendation
```

Each `#variable` is a slot the Executor fills. The Planner sees these variables without waiting for execution. This reduces LLM calls because the Planner only runs once and the Executor fills slots deterministically.

```mermaid
sequenceDiagram
    participant U as User
    participant P as Planner
    participant E as Executor
    participant R as Replanner

    U->>P: "Plan a trip to Tokyo"
    P->>P: Generate plan with #vars
    P->>E: Step 1: Search flights → #f
    E-->>R: #f = result
    R->>R: Review; plan OK
    R->>E: Step 2: Search hotels → #h
    E-->>R: #h = result
    R->>R: Review; revise Step 3
    R->>E: Step 3: Combine #f + #h
    E-->>U: Final recommendation
```

---

## Key Equations

### Variable Binding Cost Model

The total cost of a plan-and-execute system is the sum of planning, execution, and replanning:

$$C_{\text{total}} = C_{\text{plan}} + \sum_{i=1}^{n} C_{\text{exec},i} + \sum_{j=1}^{r} C_{\text{replan},j}$$

<!-- eli5-skip: explained in prose above -->

Read this as: one planning call, plus one execution call per step, plus one replanning call per revision. ReWOO reduces replanning by binding outputs to variables upfront.

| Symbol | Meaning |
|---|---|
| $C_{\text{plan}}$ | Cost of initial plan generation |
| $C_{\text{exec},i}$ | Cost of executing step $i$ |
| $C_{\text{replan},j}$ | Cost of revision $j$ |
| $n$ | Number of steps in the plan |
| $r$ | Number of replanning cycles |

**Mini-example:** A 5-step task with 2 replans: $C_{\text{plan}} + 5C_{\text{exec}} + 2C_{\text{replan}}$. If each LLM call costs \$0.01, total = \$0.08. Pure ReAct doing 15 cycles = \$0.15.

???+ eli5 "🧸 Explain Like I'm 5"
    You're making a list of snacks to buy for a party. First you write the list (that's planning). Then you go to the store and find each snack (that's executing each step). If the store is out of chips, you cross chips off the list and add pretzels instead (that's replanning). The total work is: writing the list, plus finding each snack, plus changing the list when things go wrong. The smarter your initial list, the fewer changes you need at the store.

---

## Code Implementation

### Plan-and-Execute Agent with Variable Binding

```python
import json
from openai import OpenAI
from typing import List, Dict

client = OpenAI()

class PlanAndExecuteAgent:
    def __init__(self, model="gpt-4o"):
        self.model = model
        self.tools = {
            "search": lambda q: f"Results for: {q}",
            "calculate": lambda expr: str(eval(expr)),
        }

    def plan(self, task: str) -> List[str]:
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": (
                    "Generate a step-by-step plan for the task. "
                    "Use #var placeholders for intermediate results. "
                    "Return a JSON list of steps."
                )},
                {"role": "user", "content": task},
            ],
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content)["steps"]

    def execute_step(self, step: str, bindings: Dict[str, str]) -> str:
        resolved = step
        for var, val in bindings.items():
            resolved = resolved.replace(f"#{var}", val)

        # Parse tool calls: tool_name(arguments)
        for tool_name, tool_fn in self.tools.items():
            if resolved.startswith(tool_name):
                arg = resolved[len(tool_name):].strip("()")
                return tool_fn(arg)

        return f"Executed: {resolved}"

    def run(self, task: str) -> str:
        steps = self.plan(task)
        bindings = {}
        final_output = ""

        for i, step in enumerate(steps):
            result = self.execute_step(step, bindings)
            # Detect variable assignment: "#var = value"
            if "=" in step and step.strip().startswith("#"):
                var_name = step.split("=")[0].strip().lstrip("#")
                bindings[var_name] = result
            final_output += f"Step {i+1}: {result}\n"

        return final_output

agent = PlanAndExecuteAgent()
output = agent.run("Plan a 3-day Tokyo itinerary")
print(output)
```

### Asynchronous Plan and Replan

```python
import asyncio
from openai import AsyncOpenAI

async def async_plan_and_execute(task: str) -> str:
    client = AsyncOpenAI()
    planner_prompt = "Generate a JSON plan with steps for: " + task

    plan_resp = await client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": planner_prompt}],
        response_format={"type": "json_object"},
    )
    plan = json.loads(plan_resp.choices[0].message.content)

    results = []
    for i, step in enumerate(plan["steps"]):
        # Each step can be executed in parallel if independent
        exec_resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"Execute step {i+1}: {step}"}],
        )
        result = exec_resp.choices[0].message.content

        # Replan if needed
        if "error" in result.lower() or "cannot" in result.lower():
            replan_resp = await client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": f"Step {i+1} failed with: {result}. Revise remaining steps.",
                }],
            )
            plan["steps"] = json.loads(replan_resp.choices[0].message.content)["steps"]

        results.append(f"Step {i+1}: {result}")

    return "\n".join(results)

output = asyncio.run(async_plan_and_execute("Research and summarize quantum computing"))
print(output)
```

---

## Interview Angle

Interviewers probe plan-and-execute to see if you understand the planning vs. acting trade-off and when each pattern wins.

!!! info "What Interviewers Want to Hear"
    - **When planning beats reacting**: Multi-step tasks with dependencies (e.g., "book a flight and hotel"). Each step's output affects the next.
    - **The cost trade-off**: Planning costs one extra LLM call but saves many ReAct cycles. ReWOO's variable binding reduces it further.
    - **Failure modes**: A bad planner cascades errors. A brittle executor can't handle plan deviations. Replanner quality determines overall robustness.

**Common question phrasings:**

1. "Design a travel booking agent. Compare ReAct vs. Plan-and-Execute for this task."
2. "How does ReWOO reduce token waste compared to standard plan-and-execute?"
3. "Walk me through how you'd handle a step that produces unexpected output in a plan-and-execute system."
4. "Your agent keeps executing steps that don't make progress. Is this a planner problem or an executor problem? How do you diagnose it?"
5. "Compare plan-and-execute to the Supervisor pattern. When would you use each?"
6. "How do you determine the right granularity for plan steps?"
7. "What happens if the plan has 20 steps and step 5 produces an error that invalidates all downstream assumptions?"
8. "Design a system where the Planner learns from past plan failures."

## Common Mistakes

- **No plan validation**: The planner generates 20 steps for a 2-step task. Always validate plan length and step specificity before execution.
- **Static plans without replanning**: A plan generated once and never revisited breaks on the first unexpected result. Replanning is not optional — it's the core feature that makes plan-and-execute robust.
- **Over-specifying steps**: "Step 1: Open browser. Step 2: Type URL. Step 3: Click search." This wastes tokens and adds fragility. Plan at the sub-task level, not the keystroke level.
- **Variable collision in ReWOO**: Two steps binding to the same `#variable`. Use unique variable names scoped to the plan.
- **No iteration limit on the replanner**: The replanner can loop forever revising the same step. Cap replanning cycles (2–3 max).
- **Ignoring step dependencies**: Executing step 3 before step 1 produces garbage. Track dependencies explicitly in the plan representation.

## Connections

- **Prerequisite:** [Agent Architectures](agent-architectures.md) — Plan-and-Execute is one of the four canonical agent patterns.
- **Prerequisite:** [Deterministic Workflows](deterministic-workflows.md) — DAG-based workflows are a special case of plan-and-execute where the plan is fixed.
- **Related:** [Reflection Patterns](reflection-patterns.md) — Replanners use reflection to evaluate step results before revising.
- **Related:** [ReWOO paper](https://arxiv.org/abs/2305.18438) — Xu et al., 2024. "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models."
- **Next:** [Tree Search Agents](tree-search-agents.md) — Instead of one plan, explore multiple plan branches in parallel.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary benefit of plan-and-execute over ReAct?", "options": ["It always produces better answers", "It reduces token waste by committing to a plan upfront and avoiding aimless ReAct loops", "It eliminates the need for tool use", "It runs faster by skipping the reasoning step"], "correct": 1, "explanation": "Plan-and-execute generates a plan upfront, which reduces the aimless exploration of ReAct loops. The Planner decomposes the task into steps once, and the Executor runs them. This is especially efficient for multi-step tasks with clear dependencies."}, {"question": "What does the Replanner do in a plan-and-execute system?", "options": ["It replaces the Planner if the Planner fails", "It reviews execution results and revises remaining steps when reality deviates from the plan", "It re-executes failed steps automatically", "It generates a completely new plan every iteration"], "correct": 1, "explanation": "The Replanner reviews each step&#39;s result and decides whether to continue, revise remaining steps, or replan entirely. This adaptivity is what makes plan-and-execute robust to unexpected outcomes."}, {"question": "How does ReWOO improve efficiency over standard plan-and-execute?", "options": ["It uses a cheaper model for execution", "It binds intermediate results to variable placeholders so the Planner doesn&#39;t need to wait for each step&#39;s output", "It skips the Planner entirely", "It runs all steps in parallel regardless of dependencies"], "correct": 1, "explanation": "ReWOO introduces variable placeholders (#var) that the Planner uses to reference future results. This means the Planner only runs once instead of consuming tokens on every replan cycle. The Executor fills each variable as it completes the respective step."}, {"question": "What is a symptom of a Planner that generates steps at the wrong granularity?", "options": ["Steps are too short, causing excessive overhead and token waste", "Steps are too coarse, making each step still require complex ReAct sub-loops", "Both — too fine-grained wastes tokens, too coarse-grained shifts the burden to the Executor", "Granularity doesn&#39;t affect plan-and-execute performance"], "correct": 2, "explanation": "Overly fine-grained steps waste tokens on plan overhead (20 steps for a 2-step task). Overly coarse steps make each step effectively a ReAct agent, defeating the purpose of planning. The sweet spot is planning at the sub-task level that takes 1-3 tool calls to complete."}, {"question": "What should happen when the Executor encounters an error during step execution?", "options": ["The system should crash and return the error to the user", "The Replanner should evaluate whether the plan needs revision and adjust remaining steps", "The Executor should retry the step until it succeeds", "The Planner should be called to regenerate the entire plan from scratch"], "correct": 1, "explanation": "When a step fails, the Replanner evaluates the error severity. If the error invalidates assumptions, it revises remaining steps. If the error makes the plan unrecoverable, it replans entirely. This is the key robustness mechanism. Unlimited retries or full replanning on every error are both wasteful."}]'></div>

