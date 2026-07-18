---
title: Deterministic / Controlled Workflow Patterns
tags:
  - genai
  - agentic-systems
  - deterministic-workflows
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Deterministic / Controlled Workflow Patterns

## TL;DR

Not every problem needs a fully autonomous agent. For regulated industries, batch processing, and production pipelines, you want predictability — the same inputs produce the same flow every time. Four patterns sit on the spectrum between fully autonomous and fully deterministic: **Prompt Chaining** (fixed sequential LLM calls), **DAG-based workflows** (directed acyclic graph of steps), **State Machine agents** (explicit states with deterministic transitions), and **Hybrid flows** (fixed structure with LLM flexibility at decision points). The more deterministic the flow, the easier it is to test, debug, and audit. The trade-off is flexibility.

**Interview key**: Map the problem constraints (auditability, latency, cost, variability) to the right point on the autonomy spectrum.

???+ eli5 "🧸 Explain Like I'm 5"
    Sometimes you don't want an AI that improvises — you want one that follows a recipe exactly the same way every time. Deterministic workflows are like assembly lines: step 1 always feeds step 2, step 2 always feeds step 3, and the output is predictable. They're easier to test, audit, and debug. Full autonomy is great for open-ended tasks; deterministic workflows are better when the steps are known and mistakes are costly.

---

## Intuition — The Assembly Line Analogy

A fully autonomous agent is a master craftsperson who builds a chair from scratch — every chair is unique, adapted to the materials and the customer's preferences. A deterministic workflow is an assembly line: each station does one thing, the order is fixed, and every product follows the same path.

Most production systems are not pure craft or pure assembly line — they're hybrid. The frame is built on an assembly line (fixed steps for safety), but the finishing is done by hand (LLM flexibility for aesthetics).

---

```mermaid
stateDiagram-v2
    [*] --> InputReceived: Task arrives
    InputReceived --> PromptChaining: Fixed sequential steps
    InputReceived --> DAGWorkflow: Conditional branching
    InputReceived --> StateMachine: Explicit state model
    InputReceived --> HybridFlow: Fixed + flexible
    PromptChaining --> StepComplete: Each step feeds next
    DAGWorkflow --> StepComplete: Parallel with deps
    StateMachine --> StepComplete: Transitions per state
    HybridFlow --> StepComplete: Mix of patterns
    StepComplete --> AuditCheck: Log all actions
    AuditCheck --> [*]: Verifiable output
```

## How It Works

### 1. Prompt Chaining (Anthropic Foundational Pattern)

The simplest deterministic workflow. Output of one LLM call becomes the input to the next in a fixed sequence. No branching, no loops, no conditional routing. Just A -> B -> C.

```mermaid
flowchart LR
    I[Input] --> P1[Prompt 1: Extract]
    P1 --> P2[Prompt 2: Analyze]
    P2 --> P3[Prompt 3: Format]
    P3 --> O[Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Prompt chaining is predictable, debuggable, and cheap. Each prompt has a single job, which means you can test and optimize each step independently.

```python
import openai

def prompt_chain(input_text: str) -> str:
    # Step 1: Extract key information
    extract = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Extract all dates, names, and dollar amounts from the text. Return as JSON."},
            {"role": "user", "content": input_text},
        ],
    )
    extracted = extract.choices[0].message.content

    # Step 2: Analyze for compliance issues
    analyze = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a compliance analyst. Flag any potential issues in the extracted data."},
            {"role": "user", "content": extracted},
        ],
    )
    analysis = analyze.choices[0].message.content

    # Step 3: Format as a compliance report
    format_report = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Format the analysis as a structured compliance report with sections: Summary, Issues Found, Recommendations."},
            {"role": "user", "content": analysis},
        ],
    )
    return format_report.choices[0].message.content
```

**When to use**: Document processing pipelines, data extraction with fixed stages, any task where each step depends on the previous and the order is known ahead of time.

**Limitation**: No flexibility. If the output of step 1 is unexpected, step 2 still runs. No branching, no error recovery.

### 2. DAG-Based Workflows

Define a directed acyclic graph of steps. Each step may use an LLM, but the flow between steps is fixed. This is like Airflow for LLM pipelines.

```mermaid
flowchart TD
    A[Ingest Document] --> B[Classify Document Type]
    B --> C1[Invoice Path]
    B --> C2[Contract Path]
    B --> C3[Email Path]
    C1 --> D1[Extract Invoice Fields]
    C2 --> D2[Extract Contract Clauses]
    C3 --> D3[Extract Email Metadata]
    D1 --> E[Validate Against Rules]
    D2 --> E
    D3 --> E
    E --> F[Generate Report]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The DAG supports parallel branches and merges but no cycles. Every run follows the same structure — the variability is in the LLM outputs within each node, not in the routing.

**When to use**: Batch document processing, multi-type data pipelines, any scenario where the processing stages are known but vary by input type.

### 3. State Machine Agents

Define explicit states and deterministic transitions between them. The LLM operates within each state, but the state transitions are fixed rules.

```text
States: [IDLE, COLLECTING_INFO, ANALYZING, DRAFTING, REVIEWING, COMPLETE]

Transitions:
  IDLE -> COLLECTING_INFO (on user message)
  COLLECTING_INFO -> ANALYZING (when sufficient info collected)
  ANALYZING -> DRAFTING (on analysis complete)
  DRAFTING -> REVIEWING (on draft generated)
  REVIEWING -> COMPLETE (on approval)
  REVIEWING -> DRAFTING (on revision requested)
```

The agent can't skip from IDLE to DRAFTING. It must follow the state machine. The LLM controls *what happens within a state* but not *which state comes next*.

Implementation with LangGraph's StateGraph:

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

class CustomerServiceState(TypedDict):
    intent: str
    collected_info: dict
    analysis: str
    draft: str
    status: str

def collect_info(state: CustomerServiceState) -> CustomerServiceState:
    # LLM-driven information gathering within this state
    response = llm.invoke(f"Ask clarifying questions for intent: {state['intent']}")
    return {**state, "status": "collecting", "collected_info": {"response": response}}

def analyze(state: CustomerServiceState) -> CustomerServiceState:
    analysis = llm.invoke(f"Analyze the case: {state['collected_info']}")
    return {**state, "status": "analyzing", "analysis": analysis}

def draft_response(state: CustomerServiceState) -> CustomerServiceState:
    draft = llm.invoke(f"Draft response based on analysis: {state['analysis']}")
    return {**state, "status": "drafting", "draft": draft}

def review(state: CustomerServiceState) -> CustomerServiceState:
    review_result = llm.invoke(f"Is this response complete and accurate? {state['draft']}")
    return {**state, "status": "reviewing"}

def route_after_review(state: CustomerServiceState) -> Literal["drafting", "complete"]:
    # Deterministic routing based on review result
    if "needs revision" in state.get("review_result", "").lower():
        return "drafting"
    return "complete"

# Build state machine
graph = StateGraph(CustomerServiceState)
graph.add_node("collect_info", collect_info)
graph.add_node("analyze", analyze)
graph.add_node("draft_response", draft_response)
graph.add_node("review", review)

graph.add_edge("collect_info", "analyze")
graph.add_edge("analyze", "draft_response")
graph.add_edge("draft_response", "review")
graph.add_conditional_edges("review", route_after_review)

graph.set_entry_point("collect_info")
graph.add_edge("complete", END)
```

**When to use**: Conversational agents with fixed protocols, customer support flows, any scenario where the process structure must be consistent.

### 4. Hybrid Flow

Fixed structure with LLM flexibility at decision points. This is the most common pattern in production — you get the auditability of deterministic flows with the adaptability of LLMs.

```mermaid
flowchart TD
    subgraph "Fixed Pipeline"
        P1[Classify Request]
        P2[Route to Handler]
    end

    subgraph "LLM-Controlled Steps"
        H1[Handler 1: Research]
        H2[Handler 2: Code]
        H3[Handler 3: Writing]
    end

    subgraph "Fixed Pipeline"
        P3[Quality Check]
        P4[Format Output]
    end

    P1 --> P2
    P2 --> H1
    P2 --> H2
    P2 --> H3
    H1 --> P3
    H2 --> P3
    H3 --> P3
    P3 --> P4

linkStyle default stroke:#888,stroke-width:1.5px;
```

The classification, routing, and output formatting are deterministic. The handler logic is fully autonomous within each path.

### 5. Template-Driven Workflows

Define the workflow in YAML or JSON. The system parses the template and executes the steps. This separates workflow logic from code — non-engineers can define and modify workflows.

```yaml
workflow:
  name: customer_complaint
  version: 1.0
  steps:
    - id: classify
      model: gpt-4o-mini
      prompt: "Classify complaint as billing, technical, or other."
      output: classification

    - id: route
      type: switch
      on: classification
      cases:
        billing: extract_billing_info
        technical: extract_technical_info
        other: escalate_human

    - id: extract_billing_info
      model: gpt-4o-mini
      prompt: "Extract invoice number, amount, and date from: {input}"

    - id: extract_technical_info
      model: gpt-4o
      prompt: "Extract error message, steps to reproduce, and environment from: {input}"

    - id: escalate_human
      type: human_approval
      message: "Unclassified complaint requiring manual review."
```

Template-driven workflows let you iterate on workflow design without deploying code. The downside is that they're harder to debug — the logic is in a data file, not in code with stack traces.

---

## Comparison

| Dimension | Autonomous Agent | State Machine | DAG | Prompt Chain |
|-----------|-----------------|---------------|-----|--------------|
| Predictability | Low | High | High | Very high |
| Testability | Hard | Easy | Easy | Very easy |
| Auditability | Hard | Easy | Easy | Very easy |
| Flexibility | High | Medium | Medium | Low |
| Error recovery | Hard (must prompt) | Easy (per-state) | Hard (restart) | Hard (restart) |
| Cost per task | High | Medium | Medium | Low |
| Use case | Research, R&D | Customer service | Batch processing | Extraction pipelines |

---

## When to Use Each

- **Prompt Chaining**: Fixed-order extraction, classification, and formatting. When every input goes through the same steps.
- **DAG**: Batch processing where inputs may follow different paths. Document processing, multi-type data pipelines.
- **State Machine**: Conversational agents with required structure. Customer support, onboarding flows, compliance interviews.
- **Hybrid**: Most production applications. Regulated workflows that need LLM judgment within fixed guardrails.
- **Template-Driven**: When non-technical stakeholders need to modify workflows. Compliance teams, operations teams.

---

## Interview Angle

**Q: When would you use a state machine agent over a fully autonomous agent?**

A: When you need auditable, repeatable behavior. Customer support with a fixed protocol — the agent must always collect info before diagnosing, diagnose before resolving. A fully autonomous agent might skip steps. The state machine enforces the protocol; the LLM fills in the content within each state.

**Q: What's the difference between prompt chaining and a DAG workflow?**

A: Prompt chaining is linear — A -> B -> C, no branching. A DAG supports parallel branches and conditional routing. Prompt chaining is cheaper and simpler for linear tasks. DAGs handle varied input types that need different processing paths.

**Q: How do you handle errors in deterministic workflows?**

A: Each node has expected outputs. Validate the schema after every LLM call. If the output doesn't match expectations, retry (with different temperature) or route to a human fallback. In DAGs, error handling is per-node — one branch can fail without taking down the whole pipeline.

**Q: What's the trade-off with template-driven workflows?**

A: Flexibility vs. debuggability. Templates let non-engineers define workflows, but when something goes wrong, you're tracing through YAML instead of code. Good for operations teams, bad for complex error scenarios.

**Q: Can you have loops in a DAG workflow?**

A: A DAG is acyclic by definition. If you need loops (retry, iterative refinement), use a state machine or embed a sub-agent that runs its own loop within a DAG node.

**Q: How does this relate to LangGraph?**

A: LangGraph's StateGraph is a state machine framework. Nodes are functions that modify state, edges are deterministic or conditional transitions. DAGs and prompt chains are special cases — a prompt chain is a linear StateGraph, a DAG is a StateGraph with no cycles and conditional edges.

---

## Common Follow-Up Questions

1. **Which pattern is cheapest?**

   Prompt chaining. Small models for simple steps, no branching overhead, easy to cache intermediate results.

2. **Which pattern is most reliable?**

   State machines. Explicit states prevent the agent from taking actions in the wrong order. Each state is testable in isolation.

3. **Can you combine patterns?**

   Yes, and you should. A state machine might use prompt chaining within a state. A DAG node might contain a sub-agent with full autonomy.

4. **How do you test deterministic workflows?**

   Unit test each node in isolation. Integration test the full flow with known inputs. The deterministic structure makes coverage easy — you enumerate the paths.

5. **What about streaming in deterministic workflows?**

   Each node can stream its output. Users see progress per step. State machines show the current state, which is a natural progress indicator.

---

## Common Mistakes

- **Using a fully autonomous agent when a prompt chain would work**: Costs more, harder to debug, less reliable. Match the autonomy level to the task variability.
- **Not validating node outputs**: LLMs can output malformed JSON, wrong schema, or missing fields. Validate at every node boundary.
- **Cycles in DAG workflows**: DAGs are acyclic. If you need iteration, use a state machine or recursion within a node.
- **Over-engineering the state machine**: Too many states make the system brittle. Aim for 5-7 states — enough to enforce structure, few enough to reason about.
- **Templates without versioning**: Workflow templates change over time without version control. Store them in git with the rest of your code.

---

## Connections

- **Agent Architectures**: Deterministic workflows are the structured counterpart to autonomous agent patterns. Plan-and-Execute is a hybrid — fixed planning, flexible execution. See [Agent Architectures](agent-architectures.md).
- **Multi-Agent Orchestration**: Supervisor agents with deterministic routing decisions sit between autonomous and deterministic. See [Multi-Agent Orchestration](multi-agent-orchestration.md).
- **Agents vs. Pipelines**: Deeper comparison of when to use autonomous agents versus deterministic pipelines. See [Agents vs. Pipelines](../comparisons/agents-vs-pipelines.md).
- **LangGraph**: LangGraph is the preferred framework for implementing state machine and DAG agents in Python.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the simplest deterministic workflow pattern?", "options": ["DAG-based workflow", "State machine agent", "Prompt chaining", "Hybrid flow"], "correct": 2, "explanation": "Prompt chaining is the simplest: output of one LLM call feeds into the next in a fixed sequence. No branching, no loops, no conditional routing. Every input follows the same path. It is predictable, debuggable, and cheap."}, {"question": "What makes state machine agents different from fully autonomous agents?", "options": ["State machines use smaller models than autonomous agents", "State machines enforce explicit states with deterministic transitions; the LLM operates within each state but cannot skip states", "State machines are always faster than autonomous agents", "State machines cannot use LLMs at all"], "correct": 1, "explanation": "State machines define explicit states (like COLLECTING_INFO, ANALYZING, DRAFTING) with fixed transition rules between them. The agent can&#39;t skip from COLLECTING_INFO to COMPLETE — it must follow the state machine. The LLM controls what happens within each state but not the state ordering."}, {"question": "Which pattern is most appropriate for a batch document processing pipeline that handles invoices, contracts, and emails differently?", "options": ["Prompt chaining", "DAG-based workflow", "State machine agent", "Template-driven workflow"], "correct": 1, "explanation": "DAGs support branching — classify the document type, then follow different processing paths for invoices, contracts, and emails. They also support parallel steps and merges, which is useful when different processing paths converge on a common validation step."}, {"question": "What is the main advantage of template-driven workflows over code-defined workflows?", "options": ["Template workflows are always faster to execute", "Non-technical stakeholders can modify workflows without deploying code", "Template workflows handle errors automatically", "Template workflows use cheaper models"], "correct": 1, "explanation": "Template-driven workflows separate workflow logic from application code. Non-engineers (compliance teams, operations) can define and modify workflows using YAML or JSON. The trade-off is less debuggability — errors in template logic can be harder to trace than errors in code."}, {"question": "What is a key requirement when using deterministic workflows with LLMs at each node?", "options": ["All nodes must use the same model", "Validate output schema at every node boundary to catch malformed LLM responses", "Eliminate all branching to keep the workflow predictable", "Use only open-source models for cost efficiency"], "correct": 1, "explanation": "LLMs can output malformed JSON, wrong schema, or missing fields. In a deterministic workflow, each step depends on the previous step&#39;s output, so schema validation at every node boundary is essential. If a node returns unexpected output, catch it early, retry, or route to a fallback."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="deterministic-workflows" data-cards='[{"front": "What are the four deterministic workflow patterns?", "back": "Prompt Chaining (fixed sequential LLM calls), DAG-based workflows (directed acyclic graph with branching), State Machine agents (explicit states with deterministic transitions), and Hybrid flows (fixed structure with LLM flexibility at decision points)."}, {"front": "What is prompt chaining?", "back": "The simplest pattern: output of one LLM call feeds into the next in a fixed sequence with no branching or loops. Each prompt has a single job, making it predictable, debuggable, and cheap."}, {"front": "How does a DAG workflow differ from prompt chaining?", "back": "DAGs support parallel branches and conditional routing based on input type, while prompt chaining is strictly linear. DAGs can classify documents and route invoices to one path and contracts to another."}, {"front": "What makes state machine agents different from autonomous agents?", "back": "State machines enforce explicit states with deterministic transition rules. The LLM controls what happens within each state but cannot skip states or change the ordering. Autonomous agents have full freedom to choose their next action."}, {"front": "When would you use a state machine over a fully autonomous agent?", "back": "When you need auditable, repeatable behavior with fixed protocols like customer support — the agent must always collect info before diagnosing and diagnose before resolving. The state machine enforces the protocol."}, {"front": "How do you handle errors in deterministic workflows?", "back": "Validate the schema after every LLM call. If output does not match expectations, retry with a different temperature or route to a human fallback. In DAGs, error handling is per-node so one branch can fail without taking down the pipeline."}, {"front": "What is a hybrid flow?", "back": "A fixed pipeline structure for classification, routing, and output formatting with fully autonomous handler logic in between. Gives the auditability of deterministic flows with the adaptability of LLMs."}, {"front": "What are template-driven workflows?", "back": "Workflows defined in YAML or JSON that separate workflow logic from code, allowing non-engineers like compliance and operations teams to modify workflows without deploying code."}, {"front": "How many states should a state machine typically have?", "back": "5-7 states is the sweet spot — enough to enforce meaningful structure, few enough to reason about and test. Too many states make the system brittle and hard to maintain."}, {"front": "What is a common mistake with DAG workflows?", "back": "Creating cycles in the directed acyclic graph. DAGs are acyclic by definition. If you need iteration or retry, use a state machine or embed a looping sub-agent within a DAG node."}]'></div>
