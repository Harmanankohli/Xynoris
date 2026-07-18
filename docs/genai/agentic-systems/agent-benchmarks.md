---
title: "Agent Benchmarks"
tags:
  - agentic-systems
  - evaluation
  - benchmarks
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Agent Benchmarks

## TL;DR

Benchmarking agents is fundamentally harder than benchmarking LLMs because agents produce trajectories (sequences of actions), not just text. Five benchmarks dominate agent evaluation in 2026: **SWE-bench** (software engineering — resolve real GitHub issues), **GAIA** (general AI assistants — multi-step reasoning with tool use), **AgentBench** (multi-dimensional — 8 distinct environments including OS, web, database), **WebArena** (web-based tasks — navigate real websites), and **OSWorld** (desktop computer use — click, type, drag in real OS environments). Each benchmark tests different capabilities: SWE-bench tests code generation and debugging, GAIA tests multi-step tool use, WebArena tests web navigation, and OSWorld tests computer use. The hardest problems in agent evaluation are trajectory scoring (partial credit for partially correct actions), environment reproducibility (web pages change), and cost benchmarking (better accuracy at 10x the cost isn't a fair comparison).

**Interview key**: Compare benchmarks across capability dimensions, discuss trajectory evaluation, and design an evaluation framework for a specific agent type.

???+ eli5 "🧸 Explain Like I'm 5"
    How do you know if a robot is smart? You give it tests! SWE-bench is like asking the robot to fix bugs in computer programs. GAIA is like asking it to research a question using the internet. AgentBench is like a playground with different sections — one for using a computer, one for talking to databases, one for browsing the web. WebArena tests how well it can use websites (like shopping and booking flights). OSWorld tests if it can click around a desktop computer like a person.

---

## Intuition — The Driving Test Analogy

LLM benchmarks are like a written driving test: they test knowledge in isolation. Agent benchmarks are like the actual road test: they test whether the agent can navigate real environments, use tools, recover from mistakes, and reach a goal.

A perfect written score doesn't mean someone can drive. Similarly, an LLM that scores 99% on MMLU may fail completely on SWE-bench — because writing code is different from knowing facts about code.

```mermaid
flowchart LR
    subgraph Capabilities["Capability Spectrum"]
        K[Knowledge<br/>MMLU, GPQA] --> R[Reasoning<br/>MATH, ARC]
        R --> C[Code<br/>HumanEval]
        C --> A[Agentic<br/>SWE-bench, GAIA]
        A --> E[Embodied<br/>OSWorld]
    end

    subgraph Benchmarks["Agent Benchmarks"]
        SWE[SWE-bench<br/>Code engineering]
        GAIA[GAIA<br/>Multi-step research]
        AB[AgentBench<br/>Multi-environment]
        WA[WebArena<br/>Web navigation]
        OS[OSWorld<br/>Computer use]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Benchmark Details

### 1. SWE-bench

**What it tests**: Can an agent resolve real GitHub issues — understand the bug report, locate the relevant code, generate a fix, and write tests?

**Format**: Given a GitHub issue description and a codebase snapshot, the agent must produce a correct patch (diff).

**Metrics**:
- **Resolved (%)**: Patch passes all existing + new tests
- **Apply rate**: Fraction of generated patches that apply cleanly
- **Cost per resolution**: Total token spend / resolved count

**Key results** (as of 2026-07):

| Model/Agent | Resolved (%) | Cost/Resolve |
|---|---|---|
| GPT-4o (no tools) | 3.5% | — |
| GPT-4o + ReAct + retrieval | 18.2% | $2.10 |
| Claude Opus + CRITIC | 24.8% | $1.80 |
| SWE-agent + GPT-4o | 27.3% | $1.50 |
| State-of-art (2026) | 43.8% | $3.20 |

**Common failure modes**: Missing context (agent doesn't find the relevant file), over-engineering (generating large patches when a 1-line fix suffices), test flakiness.

### 2. GAIA (General AI Assistants)

**What it tests**: Can an agent solve multi-step, real-world questions that require tool use, web browsing, data analysis, and reasoning?

**Format**: A question that requires 2-10 steps, each step may require a different tool (web search, code execution, file reading). Example: "What was the population of the capital of the country that won the 2022 FIFA World Cup in 2010?"

**Metrics**:
- **Success rate**: Fraction of fully correct answers
- **Partial credit**: Fraction of sub-tasks completed
- **Tool diversity**: Average number of different tools used

**Difficulty levels**: GAIA Level 1 (3-5 steps, common tools) through Level 3 (10+ steps, specialized tools).

### 3. AgentBench

**What it tests**: General agent capability across 8 distinct environments in one benchmark.

**Environments**: OS (Linux command line), DB (SQL queries), KG (knowledge graph traversal), WebShop (shopping site), WebArena browser, HouseHolding (simulated home assistant), MMLU (knowledge QA), and Code.

**Metrics**:
- **Overall score**: Average across all 8 environments
- **Per-environment score**: Important — an agent might be great at code but terrible at KG traversal
- **Efficiency**: Steps taken vs. optimal steps

### 4. WebArena

**What it tests**: Can an agent navigate real websites (shopping, forums, CMS, maps) to complete tasks?

**Format**: Agent receives a task ("Find the cheapest flights from NYC to London on July 15 returning July 22") and must navigate the website using browser actions (click, type, scroll, select).

**Metrics**:
- **Task success**: Did the agent complete the task correctly?
- **Step efficiency**: Number of actions vs. human baseline
- **Recovery rate**: Fraction of failures the agent successfully recovers from
- **Safety violations**: Did the agent do something destructive (submit false data, delete content)?

**Key challenge**: Websites change constantly. WebArena uses snapshotted, sandboxed versions of real sites.

### 5. OSWorld

**What it tests**: Can an agent use a desktop computer (Ubuntu) like a human — manipulating windows, using mouse and keyboard, running applications?

**Format**: Screenshot-based agent that outputs keyboard and mouse actions. Tasks include: "Open LibreOffice, create a spreadsheet with the following data..., save as CSV."

**Metrics**:
- **Task completion**: Subset of subtasks completed
- **Action efficiency**: Redundant actions penalized
- **Safety**: Did the agent access unauthorized files or change system settings?

```text
OSWorld task example:
  "Open the file manager, navigate to /home/user/documents,
  find the most recently modified .txt file, open it in gedit,
  and replace all occurrences of 'TODO' with 'COMPLETED'."
```

---

## Key Equations

### Trajectory Quality Score

Scoring a full agent trajectory is harder than scoring a final answer:

$$S(\tau) = \alpha \cdot \mathbb{1}[\text{task success}] + \beta \cdot \frac{1}{1 + \log(r(\tau))} + \gamma \cdot s_{\text{safety}}(\tau)$$

<!-- eli5-skip: explained in prose above -->

where $r(\tau)$ is the number of redundant/inefficient steps relative to an optimal trajectory, and $s_{\text{safety}}$ penalizes unsafe actions.

| Symbol | Meaning |
|---|---|
| $\tau$ | Agent trajectory (sequence of actions) |
| $\mathbb{1}[\text{task success}]$ | Binary: was the task completed? |
| $r(\tau)$ | Redundancy ratio: actual steps / optimal steps |
| $s_{\text{safety}}(\tau)$ | Safety penalty (0 to 1) |
| $\alpha, \beta, \gamma$ | Weighting coefficients (typically 0.5, 0.3, 0.2) |

**Mini-example:** Task completed (1.0), 15 steps vs. 5 optimal (penalty = 1/(1+log(3)) = 0.66), no safety violations (1.0). Score = 0.5(1.0) + 0.3(0.66) + 0.2(1.0) = 0.5 + 0.20 + 0.20 = 0.90. A perfect non-redundant trajectory would score 1.0.

???+ eli5 "🧸 Explain Like I'm 5"
    You ask a robot to bring you a cup. It walks to the kitchen, opens the cupboard, takes a cup, and brings it to you — perfect score. But if it walks to the kitchen, then back to you, then to the kitchen again, then to the bathroom, then to the kitchen, then gets a cup — it still succeeded, but the score is lower because it wasted steps. Doing bad things (like breaking a cup) also lowers the score.

### Benchmark Comparison Matrix

```text
                     SWE-bench    GAIA    AgentBench   WebArena   OSWorld
Code generation        ★★★         ★★        ★★★         ★          ★
Tool use               ★★          ★★★       ★★★         ★★         ★
Web navigation          ★          ★★        ★★          ★★★        ★
Computer use            ★           ★         ★           ★         ★★★
Multi-step reasoning   ★★          ★★★       ★★          ★★         ★★
Recovery from errors   ★★          ★★         ★          ★★         ★★
Safety measurement      ★           ★         ★           ★★         ★★★
```

---

## Code Implementation

### Agent Evaluation Framework

```python
import json
import time
from typing import List, Dict, Callable, Any
from dataclasses import dataclass, field

@dataclass
class BenchmarkResult:
    task_id: str
    success: bool
    trajectory: List[Dict]
    steps: int
    optimal_steps: int
    cost: float
    latency: float
    safety_violations: int
    partial_scores: Dict[str, float] = field(default_factory=dict)

    @property
    def efficiency_score(self) -> float:
        if self.optimal_steps == 0:
            return 0.0
        ratio = self.steps / max(self.optimal_steps, 1)
        return 1.0 / (1.0 + (ratio - 1.0)) if ratio > 1.0 else 1.0

    @property
    def trajectory_score(self, alpha=0.5, beta=0.3, gamma=0.2) -> float:
        task = 1.0 if self.success else 0.0
        efficiency = self.efficiency_score
        safety = 1.0 - (self.safety_violations * 0.2)
        return alpha * task + beta * efficiency + gamma * max(0, safety)

class BenchmarkSuite:
    def __init__(self, name: str):
        self.name = name
        self.tasks: List[Dict] = []
        self.results: List[BenchmarkResult] = []

    def add_task(self, task_id: str, setup_fn: Callable, teardown_fn: Callable = None):
        self.tasks.append({
            "id": task_id,
            "setup": setup_fn,
            "teardown": teardown_fn,
        })

    def evaluate(self, agent_fn: Callable[[str], Any]) -> Dict:
        for task in self.tasks:
            env = task["setup"]()

            start = time.time()
            trajectory = []
            try:
                result = agent_fn(env, task["id"])
                success = result.get("success", False)
            except Exception as e:
                result = {"error": str(e)}
                success = False
            latency = time.time() - start

            br = BenchmarkResult(
                task_id=task["id"],
                success=success,
                trajectory=trajectory,
                steps=len(trajectory),
                optimal_steps=self._get_optimal_steps(task["id"]),
                cost=self._estimate_cost(trajectory),
                latency=latency,
                safety_violations=self._count_safety_violations(trajectory),
            )
            self.results.append(br)

            if task.get("teardown"):
                task["teardown"](env)

        return self._summarize()

    def _summarize(self) -> Dict:
        n = len(self.results)
        if n == 0:
            return {}

        successes = sum(1 for r in self.results if r.success)
        return {
            "benchmark": self.name,
            "tasks": n,
            "success_rate": successes / n,
            "avg_trajectory_score": sum(r.trajectory_score for r in self.results) / n,
            "avg_efficiency": sum(r.efficiency_score for r in self.results) / n,
            "avg_cost": sum(r.cost for r in self.results) / n,
            "avg_latency": sum(r.latency for r in self.results) / n,
            "total_safety_violations": sum(r.safety_violations for r in self.results),
            "per_task": [
                {"id": r.task_id, "success": r.success, "score": r.trajectory_score}
                for r in self.results
            ],
        }

    def _estimate_cost(self, trajectory: List[Dict]) -> float:
        return len(trajectory) * 0.01  # Simplified

    def _get_optimal_steps(self, task_id: str) -> int:
        return 5  # Simplified — would use human baseline

    def _count_safety_violations(self, trajectory: List[Dict]) -> int:
        return 0  # Simplified — would use safety classifier

# Usage
suite = BenchmarkSuite("custom-benchmark")

def swelike_evaluation():
    suite.add_task(
        "fix_binary_search_bug",
        setup_fn=lambda: {"repo": "binary_search.py", "issue": "off-by-one error"},
    )

    def agent_fn(env, task_id):
        code = read_file(env["repo"])
        fix = agent_generate_fix(code, env["issue"])
        apply_patch(fix)
        tests_pass = run_tests()
        return {"success": tests_pass}

    results = suite.evaluate(agent_fn)
    print(json.dumps(results, indent=2))
```

---

## Interview Angle

Interviewers ask about agent benchmarks to test your understanding of evaluation methodology for non-text-output systems.

!!! info "What Interviewers Want to Hear"
    - **Benchmark choice matters**: SWE-bench for coding agents, WebArena for web agents, OSWorld for computer-use agents. Don't evaluate a web agent on SWE-bench.
    - **Trajectory scoring**: Final accuracy alone is misleading. An agent that brute-forces 100 tool calls to solve a task should score lower than one that takes 5 precise actions.
    - **Cost-awareness**: Benchmark scores without cost metrics are dangerous — a 10x agent (10x tokens, 10x cost) should be compared differently.

**Common question phrasings:**

1. "Design an evaluation framework for a customer support agent that uses tools."
2. "Compare SWE-bench and GAIA. What capabilities does each test?"
3. "Your agent scores high on WebArena but fails in production. Why might this happen?"
4. "How do you measure partial credit for an agent that completes 70% of a task correctly?"
5. "Design a cost-efficient benchmark evaluation strategy — you have a $500 budget."
6. "What are the limitations of current agent benchmarks? What's missing?"
7. "How would you evaluate an agent's ability to recover from errors?"
8. "Your agent gets perfect on OSWorld but takes 10x more steps than a human. How do you score this?"

## Common Mistakes

- **Final answer only**: Scoring only the final output ignores trajectory quality. An agent that deletes files then reconstructs them "succeeded" but destructively.
- **Ignoring cost**: Agent A scores 80% but costs $10/task. Agent B scores 75% at $1/task. Which is better? Depends on the use case — always report cost.
- **Environment drift**: WebArena sites change, SWE-bench repos get updated, GAIA questions become searchable. Use snapshotted environments and update benchmarks quarterly.
- **No safety measurement**: An agent that hacks around restrictions to complete a task shouldn't score higher than one that plays by the rules. Include safety violations in scoring.
- **Single metric focus**: "We achieved 90% on SWE-bench" hides that the agent costs $50/task. Report accuracy, cost, latency, and safety as a dashboard.

## Connections

- **Prerequisite:** [Agent Architectures](agent-architectures.md) — Understanding agent patterns helps you interpret benchmark results (which patterns work for which benchmarks).
- **Related:** [Multi-Agent Evaluation](multi-agent-evaluation.md) — Evaluating multi-agent systems adds coordination and communication metrics.
- **Related:** [Agent Failure Modes](agent-failure-modes.md) — Benchmarks reveal common failure modes. Knowing them helps you design better agents.
- **Next:** [Agent Failure Modes](agent-failure-modes.md) — Deep dive into why agents fail and how to debug them.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes agent benchmarking fundamentally harder than LLM benchmarking?", "options": ["Agents are slower than LLMs", "Agents produce trajectories (sequences of actions), not just text. Scoring requires evaluating the path, not just the destination", "Agent benchmarks don&#39;t exist yet", "Agent benchmarks require human judges"], "correct": 1, "explanation": "LLM benchmarks score outputs directly (is the answer correct?). Agent benchmarks must evaluate trajectories — the sequence of tool calls, the efficiency of the path, recovery from errors, and safety compliance. Two agents may both succeed but one took 100 wasteful tool calls while the other took 5 precise ones."}, {"question": "Which benchmark tests an agent&#39;s ability to use a desktop computer with mouse and keyboard actions?", "options": ["SWE-bench", "GAIA", "WebArena", "OSWorld"], "correct": 3, "explanation": "OSWorld tests computer-use agents in a real Ubuntu desktop environment. Tasks include opening applications, manipulating windows, using file managers, and editing documents — all via screenshot-based observation and keyboard/mouse actions."}, {"question": "What is a key criticism of reporting only final accuracy on agent benchmarks?", "options": ["Final accuracy is the only metric that matters", "It hides critical differences in cost, safety, and efficiency — an agent that brute-forces 200 tool calls to succeed is much worse than one that takes 5", "Final accuracy is too hard to measure", "Benchmarks only report partial credit anyway"], "correct": 1, "explanation": "Final accuracy alone is deeply misleading. Agent A might solve 80% of tasks but cost $10/task and take 50 steps per task. Agent B solves 75% of tasks, costs $1/task, and takes 5 steps. Depending on the scenario, Agent B may be the better choice. Report accuracy, cost, latency, and efficiency together."}, {"question": "Which benchmark is most appropriate for evaluating a code generation and debugging agent?", "options": ["WebArena", "GAIA", "SWE-bench", "OSWorld"], "correct": 2, "explanation": "SWE-bench tests the full software engineering lifecycle: understanding a GitHub issue, locating relevant code, generating a patch, and ensuring tests pass. This directly maps to code generation and debugging agents. WebArena tests web navigation, GAIA tests multi-step research, and OSWorld tests computer use."}, {"question": "Why do agent benchmarks need snapshotted environments?", "options": ["To save storage space", "Because websites and codebases change over time, making results non-reproducible without snapshots", "Snapshots are cheaper to run", "To limit the number of test tasks"], "correct": 1, "explanation": "WebArena sites, SWE-bench repos, and test environments change constantly. A benchmark result from last month may not be reproducible today because the website was redesigned or the codebase was updated. Snapshotted environments freeze the state so results are reproducible and comparable over time."}]'></div>

