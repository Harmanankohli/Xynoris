---
title: "Multi-Agent Patterns"
tags:
  - agentic-systems
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Multi-Agent Patterns

## TL;DR

Multi-agent systems follow recurring architectural patterns that solve specific coordination problems. The **Supervisor pattern** uses a central agent that decomposes tasks and delegates to specialists. **Hierarchical patterns** extend this with multiple levels of delegation — a supervisor can have sub-supervisors. The **Debate pattern** has agents argue different positions with a judge synthesizing the result. **Role specialization** assigns fixed roles (researcher, coder, writer, reviewer) with dedicated tools and prompts. The choice of pattern depends on task characteristics: sequential tasks need pipelines, judgment tasks need debate, complex tasks need hierarchy. The hard problem is knowing when a simpler pattern would suffice — most teams over-engineer their first multi-agent system.

**Interview key**: You're building a system that researches a topic, generates code, tests it, and writes documentation — walk through which pattern you'd use and why.

???+ eli5 "🧸 Explain Like I'm 5"
    Think about how a school project gets done. One way: the teacher (supervisor) gives each kid a job — Sarah researches, Jamal writes, Emma draws. Another way: kids debate which topic is best and vote. Another: each kid has a special job (researcher, writer, artist) and they pass the project along. Multi-agent patterns are these different ways of organizing a team. The trick is picking the right one — you wouldn't debate what color to paint the fence; you'd just have one kid do it.

---

## Intuition — The Software Team Analogy

A software team has multiple patterns for getting work done:

| Pattern | Team Analogy | Multi-Agent Equivalent |
|---|---|---|
| **Supervisor** | Engineering manager assigns tickets to specialists | Central agent routes subtasks |
| **Hierarchical** | VP → Directors → Managers → ICs | Nested delegation with abstraction layers |
| **Debate** | Design review with advocates and critics | Agents argue positions, judge decides |
| **Role specialization** | Frontend, backend, infra, QA teams | Each agent has fixed tools and prompts |
| **Sequential pipeline** | Design → Develop → Review → Deploy | Chain of agents, each output feeds next |

Each pattern has a different cost structure, failure mode, and latency profile. The chart below maps them:

```mermaid
graph TD
    subgraph "Pattern Selection Guide"
        T[Task Input] --> D{Decision Tree}
        D -->|"Clear sequential stages"| SEQ[Sequential Pipeline]
        D -->|"Need multiple perspectives"| DEB[Debate Pattern]
        D -->|"Complex, decomposable"| SUP[Supervisor Pattern]
        D -->|"Many layers of expertise"| HIE[Hierarchical Pattern]
        D -->|"Fixed, well-defined roles"| ROLE[Role Specialization]
    end

    SEQ --> O[Output]
    DEB --> J[Judge Agent]
    SUP --> SYNTH[Synthesis]
    HIE --> SYNTH
    ROLE --> O

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Supervisor Pattern

A single supervisor agent routes tasks to specialist worker agents. The supervisor doesn't execute — it decomposes, delegates, and synthesizes.

```mermaid
flowchart TD
    U[Task] --> S[Supervisor]
    S -->|"Research"| R[Researcher Agent]
    S -->|"Code"| C[Coder Agent]
    S -->|"Review"| V[Reviewer Agent]
    S -->|"Write"| W[Writer Agent]
    R --> S
    C --> S
    V --> S
    W --> S
    S --> O[Final Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use**: Tasks that need different expertise domains (research + code + writing), when subtasks can run in parallel, when you need separation of concerns.

**Key design decisions**:
- **Routing logic**: Rule-based (hardcoded mapping), LLM-based (supervisor decides), or hybrid
- **Synthesis strategy**: Concatenation, summarization, or structured merge
- **Error handling**: If one worker fails, does the supervisor retry, reroute, or escalate?

### 2. Hierarchical Pattern

Multiple layers of supervisors. Each supervisor decomposes its task and delegates to sub-supervisors or workers. This mirrors organizational hierarchies.

```mermaid
flowchart TD
    T[Complex Task] --> S1[Lead Supervisor]
    S1 --> S2["Research Supervisor"]
    S1 --> S3["Engineering Supervisor"]
    S1 --> S4["QA Supervisor"]

    S2 --> R1["Web Researcher"]
    S2 --> R2["Academic Researcher"]
    S2 --> R3["Data Analyst"]

    S3 --> E1["Frontend Agent"]
    S3 --> E2["Backend Agent"]
    S3 --> E3["DevOps Agent"]

    S4 --> Q1["Test Writer"]
    S4 --> Q2["Penetration Tester"]

    R1 --> S2
    R2 --> S2
    R3 --> S2
    S2 --> S1

    E1 --> S3
    E2 --> S3
    E3 --> S3
    S3 --> S1

    Q1 --> S4
    Q2 --> S4
    S4 --> S1

    S1 --> O[Final Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use**: Very large or complex tasks that need multiple levels of decomposition, when you have more than 5-7 agents (group them under supervisors).

**Key design decisions**:
- **Max depth**: Limit to 2-3 levels. Beyond that, communication overhead dominates.
- **State propagation**: Each level needs access to relevant parent state but not sibling state.
- **Conflict resolution**: When sub-supervisors disagree, the parent supervisor decides.

### 3. Debate Pattern

Multiple agents argue different positions. A judge agent synthesizes the best answer after N rounds of debate.

```mermaid
sequenceDiagram
    participant J as Judge
    participant A as Agent A (Pro)
    participant B as Agent B (Con)

    J->>J: Define debate question
    J->>A: Present pro position
    J->>B: Present con position
    A->>J: Round 1 argument
    B->>J: Round 1 argument
    J->>A: Rebuttal request
    J->>B: Rebuttal request
    A->>J: Round 2 argument
    B->>J: Round 2 argument
    J->>J: Synthesize final answer
```

**When to use**: Decision-making with trade-offs, code review (one agent writes, one critiques), fact-checking, policy analysis.

**Variants**:
- **Socrates**: One agent proposes, another challenges every claim
- **Multi-perspective**: N agents each take a different viewpoint (technical, business, ethical)
- **Adversarial**: One agent tries to produce correct output, another tries to find flaws

**Key design decisions**:
- **Number of rounds**: 2-3 rounds typically sufficient. More rounds show diminishing returns and may amplify polarization.
- **Judge prompt**: Must handle conflicting evidence. The judge should evaluate arguments on merit, not confidence.
- **Rebuttal structure**: Should agents see each other's arguments or only the judge's questions? Full visibility enables stronger rebuttals but may cause echo chambers.

### 4. Role Specialization

Each agent has a fixed role with a dedicated system prompt, tool set, and evaluation criteria. Roles are predefined and don't change between tasks.

```mermaid
flowchart LR
    subgraph "Role Specialization"
        direction LR
        R[Researcher<br/>Tools: web search, arxiv<br/>Prompt: Find info]
        C[Coder<br/>Tools: REPL, file editor<br/>Prompt: Write code]
        T[Tester<br/>Tools: test runner<br/>Prompt: Find bugs]
        W[Writer<br/>Tools: none<br/>Prompt: Synthesize]
    end

    Task --> R --> C --> T --> W --> Output

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Common roles**:

| Role | System Prompt Focus | Tools |
|---|---|---|
| **Researcher** | Find and synthesize information | Web search, arxiv, document reader |
| **Coder** | Write functional, tested code | Code interpreter, file system, git |
| **Reviewer** | Find bugs, security issues, improvements | Code analysis, linting |
| **Writer** | Clear, accurate prose | None (or style guide) |
| **Planner** | Task decomposition, dependency analysis | None (or schedule optimizer) |
| **Validator** | Verify against requirements | Test runner, schema validator |

**When to use**: Well-understood domains with clear role boundaries, when you want each agent to develop deep expertise in one area.

### 5. Sequential Pipeline

Agents execute in a fixed order. Each agent's output becomes the next agent's input.

```mermaid
flowchart LR
    I[Input] --> A1[Stage 1] --> A2[Stage 2] --> A3[Stage 3] --> O[Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use**: Clear stage boundaries, sequential dependencies (must research before writing), content generation pipelines.

### Pattern Selection Matrix

| Task Type | Best Pattern | Why |
|---|---|---|
| Content generation (research → draft → review) | Sequential pipeline | Clear stage boundaries, sequential dependencies |
| Code review (author + critic) | Debate | Multiple perspectives improve quality |
| Customer support (routing + resolution) | Supervisor | Different expertise per query type |
| Large software project | Hierarchical | Too many agents for flat supervisor |
| Document processing pipeline | Sequential pipeline | Fixed order of operations |
| Strategic decision analysis | Debate | Trade-off analysis benefits from debate |
| Multi-domain analysis (tech + business + risk) | Role specialization + Parallel | Independent analysis, then synthesis |

---

## Code Implementation

### Supervisor Pattern with LangGraph

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal
import operator

class SupervisorState(TypedDict):
    messages: list
    next: str
    research: str
    code: str
    review: str

def supervisor_node(state: SupervisorState) -> dict:
    prompt = f"""Route this task to the best agent.
Task: {state['messages'][-1]['content']}
Choose: researcher (needs info), coder (needs code), reviewer (needs review), FINISH"""
    decision = call_llm(prompt)  # returns "researcher", "coder", "reviewer", or "FINISH"
    return {"next": decision}

def researcher_node(state: SupervisorState) -> dict:
    result = call_llm("Research specialist. Find information about: " + state['messages'][-1]['content'])
    return {"research": result, "messages": state['messages']}

def coder_node(state: SupervisorState) -> dict:
    result = call_llm("Code specialist. Write code based on research: " + state.get('research', ''))
    return {"code": result, "messages": state['messages']}

def reviewer_node(state: SupervisorState) -> dict:
    result = call_llm("Reviewer. Review this code: " + state.get('code', ''))
    return {"review": result, "messages": state['messages']}

def router(state: SupervisorState) -> Literal["researcher", "coder", "reviewer", "__end__"]:
    if state["next"] == "FINISH":
        return "__end__"
    return state["next"]

graph = StateGraph(SupervisorState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("researcher", researcher_node)
graph.add_node("coder", coder_node)
graph.add_node("reviewer", reviewer_node)

graph.set_entry_point("supervisor")
graph.add_conditional_edges("supervisor", router)
for worker in ["researcher", "coder", "reviewer"]:
    graph.add_edge(worker, "supervisor")

app = graph.compile()
```

### Debate Pattern Implementation

```python
import asyncio
from dataclasses import dataclass, field

@dataclass
class DebateRound:
    agent_a_arg: str = ""
    agent_b_arg: str = ""

@dataclass
class DebateState:
    question: str
    rounds: list[DebateRound] = field(default_factory=list)
    max_rounds: int = 3

async def agent_pro(state: DebateState, round_num: int, opponent_arg: str = "") -> str:
    prompt = f"""You are arguing FOR the proposition: {state.question}
{'Opponent said: ' + opponent_arg if opponent_arg else 'Make your best case.'}
Round {round_num + 1}. Be persuasive but honest."""
    return call_llm_async(prompt)

async def agent_con(state: DebateState, round_num: int, opponent_arg: str = "") -> str:
    prompt = f"""You are arguing AGAINST the proposition: {state.question}
{'Opponent said: ' + opponent_arg if opponent_arg else 'Make your best case.'}
Round {round_num + 1}. Be critical but fair."""
    return call_llm_async(prompt)

async def judge(state: DebateState) -> str:
    transcript = "\n\n".join(
        f"Round {i+1}:\nPro: {r.agent_a_arg}\nCon: {r.agent_b_arg}"
        for i, r in enumerate(state.rounds)
    )
    prompt = f"""Based on this debate, synthesize the best answer.
Question: {state.question}
Debate transcript:
{transcript}

Provide a balanced, evidence-based conclusion."""
    return call_llm_async(prompt)

async def run_debate(question: str, max_rounds: int = 3) -> str:
    state = DebateState(question=question, max_rounds=max_rounds)
    prev_a = prev_b = ""

    for round_num in range(max_rounds):
        a_arg, b_arg = await asyncio.gather(
            agent_pro(state, round_num, prev_b),
            agent_con(state, round_num, prev_a)
        )
        state.rounds.append(DebateRound(agent_a_arg=a_arg, agent_b_arg=b_arg))
        prev_a, prev_b = a_arg, b_arg

    final = await judge(state)
    return final

result = asyncio.run(run_debate("Should we use microservices or monolith for a startup?"))
print(result)
```

### Role Specialization with CrewAI

```python
from crewai import Agent, Task, Crew

researcher = Agent(
    role="Research Specialist",
    goal="Find comprehensive, accurate information",
    backstory="Expert researcher with search and analysis skills",
    tools=[web_search_tool, arxiv_tool],
    llm="gpt-4o"
)

coder = Agent(
    role="Code Specialist",
    goal="Write clean, tested, correct code",
    backstory="Senior software engineer",
    tools=[python_repl, file_editor],
    llm="gpt-4o"
)

reviewer = Agent(
    role="Code Reviewer",
    goal="Find bugs, security issues, and improvements",
    backstory="Expert code reviewer with security background",
    tools=[code_analysis_tool],
    llm="gpt-4o"
)

research_task = Task(
    description="Research best practices for implementing OAuth2 in Python",
    expected_output="Research summary with sources",
    agent=researcher
)

code_task = Task(
    description="Implement OAuth2 client based on research",
    expected_output="Working Python OAuth2 implementation",
    agent=coder,
    context=[research_task]
)

review_task = Task(
    description="Review the OAuth2 implementation for security issues",
    expected_output="Review report with findings and fixes",
    agent=reviewer,
    context=[code_task]
)

crew = Crew(
    agents=[researcher, coder, reviewer],
    tasks=[research_task, code_task, review_task],
    verbose=True
)

result = crew.kickoff()
```

---

## Interview Angle

**Q: Compare the Supervisor and Debate patterns — when would you choose one over the other?**

A: Supervisor is for task decomposition — you know the subtasks needed and want to route them to specialists. Debate is for judgment — you need multiple perspectives to make a decision. Choose supervisor when you have a clear plan and just need execution. Choose debate when the right answer is uncertain and you need adversarial testing of assumptions. In practice, many systems combine them: a supervisor routes work, and within a complex decision, workers use debate.

**Q: What's the main failure mode of hierarchical multi-agent systems?**

A: Communication overhead and state complexity. Each hierarchy level adds latency — a request to a depth-3 hierarchy goes through 6 hops (down 3, up 3). State must be propagated correctly at each level. The most common failure: a lower-level agent makes a decision that contradicts the parent's intent, and the parent doesn't catch it because it only sees the summarized output. Mitigation: pass the parent's original instructions alongside the subtask, and include coherence checks at each level.

**Q: How many agents should a multi-agent system have?**

A: Rule of thumb: 3-5 agents for most tasks. Beyond 5, coordination overhead dominates. If you need more, use hierarchical grouping to limit the span of control at each level. Each supervisor should manage 3-7 direct reports — the same as human organizations. More than 7, and the supervisor's context window fills with routing decisions instead of content.

---

## Common Follow-Up Questions

1. **Can patterns be combined?**

   Yes. A common hybrid: supervisor pattern for top-level routing, debate pattern within specific workers for decision-making, sequential pipeline for well-defined stages. The patterns compose.

2. **How do you handle an agent that doesn't complete its task?**

   Timeout with retry (2-3 attempts), then reroute to a different agent with similar capabilities, then escalate to human. Log the failure and update the supervisor's routing model.

3. **What's the debate pattern's weakness?**

   Polarization: agents dig into their positions and become more extreme over rounds. The judge needs to detect this and weigh arguments objectively. Also, cost scales linearly with rounds × agents.

4. **How do role-specialized agents acquire their expertise?**

   Through system prompts, tool sets, and few-shot examples. The system prompt defines the role's identity and goals. The tools define what actions the agent can take. Fine-tuned models for specific roles improve quality but add deployment complexity.

5. **When should you NOT use a multi-agent system?**

   When a single agent with good tools suffices. Multi-agent adds latency, cost, and failure modes. Start with a single agent, add agents only when you observe quality improvements that justify the overhead.

---

## Common Mistakes

- **Using the supervisor pattern when the debate pattern is needed**: The supervisor assumes the task can be decomposed correctly. For judgment calls (should we use X or Y?), decomposition doesn't help — you need debate.
- **Flat hierarchy with too many agents**: A supervisor managing 15 agents spends all its time routing and none synthesizing. Keep the span of control under 7 agents.
- **No termination condition in debate**: Debate rounds can continue indefinitely if no stopping criteria are set. Fix the number of rounds or use a convergence check.
- **Role overlap**: Two agents with similar prompts and tools create redundancy without benefit. Ensure each role has a distinct purpose, prompt, and tool set.
- **Ignoring the cost of synthesis**: The supervisor/judge must read all worker outputs. With many agents, synthesis becomes the bottleneck. Structure outputs (JSON schema) so the supervisor can parse, not just read.

---

## Connections

- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: The implementation mechanics behind these patterns — state management, routing, LangGraph patterns. Patterns are the what; orchestration is the how.
- **[Multi-Agent Communication](multi-agent-communication.md)**: Communication protocols vary by pattern — debate uses broadcast, supervisor uses point-to-point, blackboard uses pub/sub.
- **[Agent Architectures](agent-architectures.md)**: Single-agent patterns (ReAct, Plan-and-Execute) compose into multi-agent systems. Each agent in a multi-agent system uses one of these architectures internally.
- **[Swarm Architectures](swarm-architectures.md)**: Alternative to structured patterns — emergent coordination without explicit supervisors or roles.
- **[Human-in-the-Loop](human-in-the-loop.md)**: When multi-agent patterns need human oversight — approval gates in supervisor, human judge in debate.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "A team building a multi-agent system has 12 specialized agents. Which pattern should they use?",
        "options": [
            "Flat supervisor pattern with the supervisor managing all 12",
            "Hierarchical pattern with 2-3 supervisors each managing 3-6 agents",
            "Debate pattern with all 12 agents arguing",
            "Sequential pipeline with all 12 agents in a chain"
        ],
        "correct": 1,
        "explanation": "A supervisor managing 12 agents has too wide a span of control — routing decisions dominate, context window fills with agent tracking, and synthesis becomes the bottleneck. Hierarchical grouping with 2-3 supervisors, each managing 3-6 agents, keeps each supervisor&#39;s cognitive load manageable."
    },
    {
        "question": "Which pattern is best suited for deciding whether to adopt a new technology?",
        "options": [
            "Sequential pipeline",
            "Debate pattern",
            "Role specialization",
            "Hierarchical pattern"
        ],
        "correct": 1,
        "explanation": "Technology adoption decisions involve trade-offs. A debate pattern lets one agent argue for the new technology and another argue against, with a judge synthesizing a balanced recommendation. This generates a more thorough analysis than a single agent&#39;s assessment."
    },
    {
        "question": "In the supervisor pattern, what happens when a worker agent fails?",
        "options": [
            "The entire system fails",
            "The supervisor can retry, reroute to another worker with similar capabilities, or escalate to a human",
            "The worker is automatically replaced by a new LLM call",
            "The supervisor ignores the failure and continues"
        ],
        "correct": 1,
        "explanation": "The supervisor pattern is designed for fault tolerance. The supervisor detects the failure (timeout, error response), retries 2-3 times, reroutes to a fallback worker if available, and escalates to human if all retries fail. The supervisor should also log the failure pattern to adjust future routing decisions."
    },
    {
        "question": "What is the primary risk of running too many debate rounds?",
        "options": [
            "The debate runs out of tokens",
            "Agent positions polarize, and the judge must weigh increasingly extreme arguments",
            "The agents refuse to continue debating",
            "The debate becomes too expensive to run"
        ],
        "correct": 1,
        "explanation": "With each round, agents may entrench in their positions and present more extreme arguments. This polarization makes the judge&#39;s job harder and can produce less balanced conclusions. Limit to 2-3 rounds, or use convergence detection to stop when positions stop evolving."
    },
    {
        "question": "When should you use a sequential pipeline over a supervisor pattern?",
        "options": [
            "When tasks have no dependencies between them",
            "When the workflow has clear, fixed stages where each stage depends on the previous one",
            "When you need to evaluate trade-offs between options",
            "When you have more than 10 agents to coordinate"
        ],
        "correct": 1,
        "explanation": "Sequential pipelines work when the stage order is fixed and each stage needs the previous stage&#39;s output. Content generation (research → draft → review → publish) is a classic example. The supervisor pattern adds unnecessary routing overhead when the path is already known."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="multi-agent-patterns" data-cards='[
    {"front": "What are the five main multi-agent patterns?", "back": "Supervisor (central router), Hierarchical (multi-level supervisors), Debate (adversarial arguments), Role specialization (fixed roles/tools), Sequential pipeline (fixed chain)."},
    {"front": "When should you use the debate pattern?", "back": "When the best answer requires weighing trade-offs, and multiple perspectives lead to better decisions. Ideal for judgment calls, code review, and policy analysis."},
    {"front": "What is the recommended span of control for a supervisor agent?", "back": "3-7 direct reports. Beyond 7, the supervisor&#39;s context fills with routing metadata instead of content. Use hierarchical grouping for larger teams."},
    {"front": "What is the main failure mode of the hierarchical pattern?", "back": "Communication overhead and state propagation errors. Deep hierarchies (4+ levels) introduce latency and risk of intent drift between levels."},
    {"front": "Can multi-agent patterns be combined?", "back": "Yes. Common hybrid: supervisor for top-level routing, debate within workers for decisions, sequential pipeline for fixed stages. Patterns compose naturally."},
    {"front": "When should you NOT use multi-agent at all?", "back": "When a single agent with good tools suffices. Multi-agent adds latency, cost, and failure modes. Start simple, add agents only when justified."}
]'></div>
