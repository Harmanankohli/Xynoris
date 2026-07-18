---
title: "Multi-Agent Evaluation"
tags:
  - agentic-systems
  - evaluation
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Multi-Agent Evaluation

## TL;DR

Evaluating multi-agent systems is fundamentally harder than evaluating single agents because you must measure not just individual capability but also **coordination quality** — how well agents work together. Coordination benchmarks test task completion with interdependent subtasks, communication efficiency, and conflict resolution. Evaluation frameworks must track trajectory-level metrics (did the agents take an efficient path?), communication metrics (were messages informative and concise?), and emergent metrics (did unplanned coordination occur?). The hard problems are credit assignment (which agent caused a failure?), sparse rewards (the joint task succeeds or fails as a whole), and reproducibility (same prompt, different agent interactions produce different results). Standard agent benchmarks (GAIA, SWE-bench, WebArena) test single agents; multi-agent benchmarks add the coordination dimension.

**Interview key**: Design an evaluation for a multi-agent system that writes, reviews, and deploys code — how do you measure the quality of the collaboration, not just the final output?

???+ eli5 "🧸 Explain Like I'm 5"
    Grading a team project is harder than grading an individual test. You can't just look at the final grade — you need to know: did they share the work fairly? Did one kid do everything? Did they communicate well or argue the whole time? Multi-agent evaluation is the same: you measure not just whether the job got done, but how well the agents worked together, how efficiently they communicated, and whether the team was more than the sum of its parts.

---

## Intuition — The Team Project Analogy

A teacher grading a team project doesn't just look at the final report. They evaluate:
- **Output quality**: Is the report correct and complete?
- **Process**: Did the team plan before starting? Did they iterate?
- **Collaboration**: Did everyone contribute? Were there conflicts?
- **Efficiency**: Did they finish on time? Were there wasted efforts?
- **Resilience**: How did they handle a team member dropping out?

```mermaid
flowchart TD
    subgraph "Multi-Agent Evaluation Dimensions"
        O[Output Quality<br/>Task completion, correctness]
        P[Process Quality<br/>Planning, iteration, adaptation]
        C[Coordination Cost<br/>Messages, latency, overhead]
        R[Resilience<br/>Recovery from failures]
        E[Emergence<br/>Unplanned coordination]
    end

    O --> FINAL["Overall Assessment"]
    P --> FINAL
    C --> FINAL
    R --> FINAL
    E --> FINAL

linkStyle default stroke:#888,stroke-width:1.5px;
```

Multi-agent evaluation is multi-dimensional because a system that produces perfect output through brute force (100 messages, 50 tool calls, lots of redundant work) is worse than a system that produces good output efficiently.

---

## How It Works

### 1. Coordination Benchmarks

| Benchmark | Domain | Description |
|---|---|---|
| **Multi-Agent Soft-Bench** | General | Tasks requiring collaboration between agents with complementary capabilities |
| **SocKET** | Social reasoning | Agents must infer beliefs, intentions, and social dynamics |
| **MATE** | Competitive agents | Zero-sum and mixed-motive games with multiple agents |
| **Overcooked-AI** | Collaborative task | Two agents must cook together in a kitchen — requires tight coordination |
| **Google Research Multi-Agent Environments** | Various | Collection of benchmarks for multi-agent reinforcement learning |
| **MESA** (Multi-Agent Systems Evaluation) | LLM agents | End-to-end evaluation of LLM-based multi-agent systems |

**Example: Overcooked-AI metrics**:

| Metric | What It Measures |
|---|---|
| **Total score** | Number of dishes served |
| **Placement efficiency** | Did agents place ingredients optimally? |
| **Movement overlap** | Did agents block each other? |
| **Coordination events** | Instances of purposeful assistance (passing ingredients) |
| **Communication rate** | How often agents signaled intent |

### 2. Evaluation Framework Components

A comprehensive evaluation framework for multi-agent systems tracks:

```yaml
evaluation:
  task:
    - name: "multi-agent-code-review"
      description: "Two agents review a PR — one finds bugs, one checks style"
      num_agents: 2
      communication_protocol: "structured_messages"

  metrics:
    output:
      - name: "bug_found_rate"
        type: "float"
        range: [0, 1]
      - name: "false_positive_rate"
        type: "float"
        range: [0, 1]
      - name: "review_completeness"
        type: "float"
        range: [0, 1]

    process:
      - name: "messages_per_review"
        type: "count"
        description: "Fewer is better — efficient communication"
      - name: "turns_to_consensus"
        type: "count"
        description: "How many rounds to agree on a review decision"
      - name: "coordination_overhead_ratio"
        type: "float"
        description: "Coordination tokens / content tokens"

    resilience:
      - name: "recovery_after_agent_fail"
        type: "bool"
        description: "Does the system complete the task if one agent fails?"
      - name: "graceful_degradation_score"
        type: "float"
        range: [0, 1]
```

### 3. Key Metrics by Category

**Output Metrics** (what was produced):

| Metric | Definition | Example |
|---|---|---|
| Task completion rate | % of tasks successfully completed | 85% of code reviews accepted |
| Solution quality | Score of the final output | F1, BLEU, accuracy, human rating |
| Pareto efficiency | Trade-off between quality and cost | Quality per dollar of LLM calls |

**Process Metrics** (how it was produced):

| Metric | Definition | Target |
|---|---|---|
| Messages per task | Total inter-agent messages | Lower is better |
| Coordination overhead | Coordination tokens / total tokens | < 30% |
| Latency | Wall-clock time from input to output | Depends on task |
| Number of rounds | Iterations before convergence | 2-3 (debate) |

**Coordination Metrics** (how well they worked together):

| Metric | Definition | How to Measure |
|---|---|---|
| Communication efficiency | Information per message | Compare message content to task relevance |
| Role clarity | Do agents stay in their assigned role? | Track actions vs. role definition |
| Conflict frequency | How often agents disagree | Count of disagreements per session |
| Conflict resolution | % of conflicts resolved without escalation | Resolved / total conflicts |
| Mutual awareness | Do agents know what other agents are doing? | Post-task survey or trajectory analysis |

**Resilience Metrics** (how they handle failure):

| Metric | Definition |
|---|---|
| Failure recovery rate | % of tasks completed despite intermediate failures |
| Degradation slope | How much quality drops when an agent is removed |
| Bypass success | Can the system work around a non-responsive agent? |

### 4. The Credit Assignment Problem

When a multi-agent system fails, which agent is responsible? This is the hardest evaluation problem.

```mermaid
flowchart LR
    A[Agent A<br/>Research] -->|"Wrong findings"| B[Agent B<br/>Analysis]
    B -->|"Bad analysis"| C[Agent C<br/>Writing]
    C -->|"Poor output"| OUT[FAIL]

    subgraph "Credit Assignment"
        CA1["Option 1: Attribute all failure to A<br/>(root cause)"]
        CA2["Option 2: Attribute to all agents equally<br/>(joint responsibility)"]
        CA3["Option 3: Counterfactual — what if each agent<br/>had perfect output?"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Solutions**:
- **Ablation studies**: Remove each agent and measure performance drop
- **Counterfactual evaluation**: Replace each agent's output with a gold-standard version and measure improvement
- **Process trace analysis**: Log every decision and trace failures backward through the dependency graph

### 5. Reproducibility Challenges

Multi-agent systems are non-deterministic in multiple ways:

| Source of Variance | Impact | Mitigation |
|---|---|---|
| LLM sampling (temperature) | Different outputs per run | Run N trials, report mean + variance |
| Agent interaction order | Different message timing changes outcomes | Control execution order in tests |
| Context window management | Different truncation strategies | Standardize context window policy |
| External API timing | Tool responses arrive at different times | Mock all external dependencies |

**Best practice**: Report task completion rate as a distribution over 10-20 runs, not a single number.

---

## Code Implementation

### Multi-Agent Evaluation Framework

```python
import json
import statistics
from dataclasses import dataclass, field
from typing import Callable
from enum import Enum

class MetricType(str, Enum):
    OUTPUT = "output"
    PROCESS = "process"
    COORDINATION = "coordination"
    RESILIENCE = "resilience"

@dataclass
class MetricResult:
    name: str
    value: float
    type: MetricType
    metadata: dict = field(default_factory=dict)

@dataclass
class Trajectory:
    """Record of a single multi-agent execution."""
    task_id: str
    messages: list[dict]
    actions: list[dict]
    final_output: str
    total_cost: float
    total_latency: float
    agent_errors: list[dict]

class MultiAgentEvaluator:
    def __init__(self, task_suite: list[dict], llm_judge: Callable | None = None):
        self.task_suite = task_suite
        self.llm_judge = llm_judge

    def evaluate_trajectory(self, trajectory: Trajectory, ground_truth: str | None = None) -> list[MetricResult]:
        results = []

        # Output metrics
        results.extend(self._eval_output(trajectory, ground_truth))

        # Process metrics
        results.extend(self._eval_process(trajectory))

        # Coordination metrics
        results.extend(self._eval_coordination(trajectory))

        return results

    def _eval_output(self, trajectory: Trajectory, ground_truth: str | None) -> list[MetricResult]:
        results = []

        if ground_truth and self.llm_judge:
            correctness = self.llm_judge(
                f"Task: {trajectory.task_id}\nOutput: {trajectory.final_output}\nExpected: {ground_truth}\nScore (0-1):"
            )
            try:
                results.append(MetricResult("correctness", float(correctness.strip()), MetricType.OUTPUT))
            except ValueError:
                results.append(MetricResult("correctness", 0.5, MetricType.OUTPUT))

        results.append(MetricResult("cost", trajectory.total_cost, MetricType.OUTPUT))
        results.append(MetricResult("latency", trajectory.total_latency, MetricType.OUTPUT))
        return results

    def _eval_process(self, trajectory: Trajectory) -> list[MetricResult]:
        results = []

        num_messages = len(trajectory.messages)
        results.append(MetricResult("message_count", num_messages, MetricType.PROCESS))

        num_actions = len(trajectory.actions)
        results.append(MetricResult("action_count", num_actions, MetricType.PROCESS))

        error_count = len(trajectory.agent_errors)
        results.append(MetricResult("error_count", error_count, MetricType.PROCESS))

        if num_messages > 0:
            overhead = sum(len(m.get("content", "")) for m in trajectory.messages)
            content = len(trajectory.final_output) if trajectory.final_output else 1
            overhead_ratio = overhead / (overhead + content)
            results.append(MetricResult("coordination_overhead_ratio", overhead_ratio, MetricType.PROCESS))

        return results

    def _eval_coordination(self, trajectory: Trajectory) -> list[MetricResult]:
        results = []

        # Count role switches (agent acting outside its role)
        role_switches = sum(
            1 for a in trajectory.actions
            if a.get("type") == "role_violation"
        )
        results.append(MetricResult("role_switches", role_switches, MetricType.COORDINATION))

        # Detect conflicts (disagreements between agents)
        conflicts = sum(
            1 for m in trajectory.messages
            if "disagree" in m.get("content", "").lower() or "conflict" in m.get("content", "").lower()
        )
        results.append(MetricResult("conflicts_detected", conflicts, MetricType.COORDINATION))

        return results

    def run_evaluation(self, agent_system: Callable, num_runs: int = 5) -> dict:
        all_results: dict[str, list[float]] = {}

        for task in self.task_suite:
            for run_idx in range(num_runs):
                trajectory = agent_system(task)
                metrics = self.evaluate_trajectory(trajectory, task.get("ground_truth"))

                for metric in metrics:
                    key = f"{task['id']}_{metric.name}"
                    all_results.setdefault(key, []).append(metric.value)

        # Aggregate
        summary = {}
        for key, values in all_results.items():
            summary[key] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
                "runs": len(values)
            }
        return summary

# Example usage
def mock_multi_agent(task: dict) -> Trajectory:
    return Trajectory(
        task_id=task.get("id", "test"),
        messages=[{"sender": "agent_a", "content": "I found a bug in line 42", "type": "message"}],
        actions=[{"agent": "agent_a", "type": "analysis", "result": "bug found"}],
        final_output="Review complete: 2 bugs found, 1 style issue",
        total_cost=0.05,
        total_latency=12.3,
        agent_errors=[]
    )

evaluator = MultiAgentEvaluator(
    task_suite=[{"id": "code_review_001", "description": "Review a Python PR for bugs", "ground_truth": "2 bugs"}],
    llm_judge=lambda p: "0.9"
)
summary = evaluator.run_evaluation(mock_multi_agent, num_runs=3)
print(json.dumps(summary, indent=2))
```

### Communication Efficiency Analyzer

```python
from dataclasses import dataclass

@dataclass
class Message:
    sender: str
    recipient: str
    content: str
    tokens: int

class CommunicationAnalyzer:
    def __init__(self, llm_judge: Callable):
        self.llm_judge = llm_judge

    def analyze(self, messages: list[Message], task_description: str) -> dict:
        total_tokens = sum(m.tokens for m in messages)
        total_messages = len(messages)

        # Content relevance
        relevant_count = 0
        for msg in messages:
            score = self.llm_judge(
                f"Task: {task_description}\nMessage: '{msg.content}'\nRelevance score (0-1):"
            )
            try:
                if float(score.strip()) > 0.5:
                    relevant_count += 1
            except ValueError:
                relevant_count += 0

        # Redundancy detection
        unique_contents = set(m.content.lower().strip() for m in messages)
        redundancy = 1.0 - (len(unique_contents) / total_messages) if total_messages > 0 else 0.0

        return {
            "total_messages": total_messages,
            "total_tokens": total_tokens,
            "relevance_rate": relevant_count / total_messages if total_messages > 0 else 0.0,
            "redundancy": redundancy,
            "tokens_per_relevant_message": total_tokens / relevant_count if relevant_count > 0 else float('inf')
        }

analyzer = CommunicationAnalyzer(lambda p: "0.8")
msgs = [
    Message("agent_a", "agent_b", "Found a SQL injection vulnerability", 15),
    Message("agent_b", "agent_a", "Can you provide the line number?", 12),
    Message("agent_a", "agent_b", "Line 42 in auth.py", 8),
]
results = analyzer.analyze(msgs, "Security code review")
print(json.dumps(results, indent=2))
```

---

## Interview Angle

**Q: How do you evaluate a multi-agent system differently from a single agent?**

A: Single-agent evaluation is straightforward — measure output quality (accuracy, F1, pass rate). Multi-agent evaluation adds three dimensions: (1) Coordination quality — how efficiently do agents communicate, resolve conflicts, and stay in role? (2) Process metrics — how many messages, turns, and tokens were spent on coordination vs. content? (3) Emergent behavior — did the system exhibit capabilities that no individual agent possesses? The hardest part is the credit assignment problem: when a multi-agent system fails, which agent caused the failure? You need ablation studies and counterfactual analysis to answer that.

**Q: What is the coordination overhead ratio and why does it matter?**

A: It's the ratio of coordination tokens (messages between agents about routing, status, and task management) to total tokens (coordination + actual work). A high ratio (> 50%) indicates the agents are spending more time managing each other than doing the actual task. This is a red flag — you may have too many agents, the wrong communication protocol, or poorly defined roles. The target is < 30% for most systems.

**Q: How do you handle non-determinism in multi-agent evaluation?**

A: Run multiple trials (10-20) and report distributions, not point estimates. Control what you can: fix temperature = 0 for evaluation runs (but this reduces realism), mock external APIs, and standardize the execution order. Report pass@k or reliability@threshold rather than a single accuracy number. The variance itself is a useful signal — high variance indicates an unstable system.

---

## Common Follow-Up Questions

1. **What metrics would you use for a debate-style multi-agent system?**

   Number of rounds to convergence, argument novelty (are agents repeating themselves?), position shift (do agents change their minds rationally?), judge consistency, and final answer quality.

2. **How do you measure if a multi-agent system is better than a single agent?**

   Compare on cost-adjusted quality: quality per dollar, quality per token, quality per second. If the single agent matches multi-agent quality at lower cost, the multi-agent system isn't justified. Also measure task types — multi-agent may be better on complex, multi-domain tasks while worse on simple ones.

3. **What's the difference between intra-agent and inter-agent evaluation?**

   Intra-agent evaluates a single agent's components (planning, tool use, memory). Inter-agent evaluates coordination between agents. A full multi-agent evaluation requires both: each agent must perform well individually, and the group must coordinate well.

4. **How do you create a multi-agent evaluation dataset?**

   Tasks must have interdependent subtasks that require coordination. Single-agent tasks adapted by adding dependencies between steps. Example: Agent A must find information → Agent B needs that information to proceed → but A and B must agree on the format. The ground truth includes both the final output and the coordination path.

5. **What is pass@k for multi-agent systems?**

   The fraction of tasks where the system succeeds in k out of k_runs attempts. Unlike single-agent pass@k (sample k responses, any correct = pass), multi-agent pass@k typically requires consistency: does the system succeed reliably across multiple runs? This matters because multi-agent systems have higher variance.

---

## Common Mistakes

- **Evaluating only the final output**: A system that produces correct answers through brute force (100 messages, 50 tool calls, redundant work) will appear better than an efficient system if you only measure output quality. Always include process and coordination metrics.
- **Single-run evaluation**: Multi-agent systems have high variance. Reporting results from one run is misleading — you might have caught the system on a good or bad day. Run at least 5-10 trials.
- **Ignoring cost in evaluation**: A system that achieves 95% accuracy costing $10/task may be worse than one at 85% costing $0.50/task. Always report cost alongside quality — or better, report the Pareto frontier of quality vs. cost.
- **No credit assignment**: When the system fails, you don't know why. Log every agent's decisions, every message, and every tool call. Trace failures backward through the dependency graph. Run ablation studies (remove each agent) to understand individual contributions.
- **Confusing coordination with collaboration**: Coordination is planned (agents follow a protocol); collaboration is emergent (agents work together without explicit coordination). Evaluate both — a system that needs heavy coordination is less robust than one that collaborates naturally.

---

## Connections

- **[Agent Benchmarks](agent-benchmarks.md)**: Single-agent benchmarks (GAIA, SWE-bench, WebArena) provide the foundation. Multi-agent evaluation builds on these by adding coordination metrics.
- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: The orchestration framework determines what can be evaluated. LangGraph's state graph enables trajectory-level evaluation; Crew AI's task graph enables task-level evaluation.
- **[Multi-Agent Patterns](multi-agent-patterns.md)**: Each pattern has different evaluation priorities — debate prioritizes argument quality, supervisor prioritizes routing accuracy, swarm prioritizes diversity and convergence.
- **[Multi-Agent Communication](multi-agent-communication.md)**: Communication efficiency is a key evaluation dimension. The A2A protocol's structured messages enable message-level evaluation.
- **[Swarm Architectures](swarm-architectures.md)**: Swarm evaluation adds diversity metrics (solution variety, exploration coverage) and emergence detection.
- **[Agent Failure Modes](agent-failure-modes.md)**: The failure taxonomy informs evaluation design — know what can fail, design metrics to detect those failures.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "Why is evaluating multi-agent systems harder than evaluating single agents?",
        "options": [
            "Multi-agent systems are always more complex to set up",
            "You must measure coordination quality, process efficiency, and credit assignment — not just output quality",
            "Multi-agent systems cannot be evaluated automatically",
            "Single-agent evaluation metrics don&#39;t apply to multi-agent systems"
        ],
        "correct": 1,
        "explanation": "Multi-agent evaluation adds three dimensions beyond output quality: coordination (how well agents work together), process (communication efficiency, overhead), and credit assignment (which agent caused failures). A system producing perfect output through brute force (100 redundant messages) is much worse than a system that produces good output efficiently."
    },
    {
        "question": "What is the coordination overhead ratio?",
        "options": [
            "The number of agents divided by the number of tasks",
            "The ratio of coordination tokens (routing, status, management) to total tokens (coordination + actual work)",
            "The time spent on coordination divided by total execution time",
            "The number of messages per minute"
        ],
        "correct": 1,
        "explanation": "Coordination overhead ratio = coordination tokens / total tokens. Coordination tokens are messages about routing, status updates, and task management. Total tokens include both coordination and actual work content. A high ratio (&gt; 50%) means agents spend more time managing each other than doing the task. Target: &lt; 30%."
    },
    {
        "question": "How should you handle non-determinism in multi-agent evaluation?",
        "options": [
            "Set temperature to 0 and ignore variance",
            "Run multiple trials (10-20), report distributions (mean, std, min, max), and report pass@k with confidence intervals",
            "Non-determinism doesn&#39;t affect multi-agent systems",
            "Average all metrics across one run"
        ],
        "correct": 1,
        "explanation": "Multi-agent systems have multiple sources of variance: LLM sampling, interaction ordering, API timing, and context window management. A single run is unreliable. Run 10-20 trials and report the distribution (mean, standard deviation, min, max). The variance itself is a useful signal — high variance indicates an unstable system."
    },
    {
        "question": "What is the credit assignment problem in multi-agent evaluation?",
        "options": [
            "Each agent tries to take credit for successes",
            "When a multi-agent system fails, it&#39;s unclear which agent(s) caused the failure due to interdependencies between agents",
            "Credit cards are needed to pay for API costs",
            "Agents must be given credit for their individual contributions"
        ],
        "correct": 1,
        "explanation": "In a pipeline like Research → Analysis → Writing, if the final output is poor, was it because the research was wrong, the analysis was flawed, or the writing was unclear? Dependencies between agent outputs make it hard to isolate failures. Solutions include ablation studies (remove each agent) and counterfactual evaluation (replace each agent&#39;s output with a gold standard)."
    },
    {
        "question": "Which metric is most important for determining if a multi-agent system is worth the complexity?",
        "options": [
            "Latency — single systems are always faster",
            "Cost-adjusted quality — quality per dollar compared to a single-agent baseline",
            "Accuracy — the highest accuracy always wins",
            "Message count — fewer messages is always better"
        ],
        "correct": 1,
        "explanation": "The fundamental question is: does the multi-agent system justify its additional cost and complexity? Compare cost-adjusted quality: quality per dollar, quality per token, quality per second. If a single agent with good tools matches the multi-agent system&#39;s quality at lower cost, the multi-agent system isn&#39;t justified. Multi-agent should only be used when the coordination overhead pays for itself in quality gains."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="multi-agent-evaluation" data-cards='[
    {"front": "What three dimensions does multi-agent evaluation add beyond output quality?", "back": "Coordination quality (how well agents work together), Process efficiency (messages, overhead, latency), Credit assignment (which agent caused failures)."},
    {"front": "What is the coordination overhead ratio?", "back": "Coordination tokens / total tokens. Target &lt; 30%. High ratio means agents waste effort on management instead of the actual task."},
    {"front": "How many runs should you evaluate a multi-agent system across?", "back": "10-20 trials. Report mean, std, min, max. Variance is a signal of system stability."},
    {"front": "What is the credit assignment problem?", "back": "When a pipeline of agents fails, identifying which agent caused the failure is hard due to interdependencies. Use ablation studies and counterfactual analysis."},
    {"front": "How do you decide if a multi-agent system is worth it?", "back": "Compare cost-adjusted quality (quality per dollar) against a single-agent baseline. Multi-agent is worth it only when coordination overhead pays for itself."},
    {"front": "What are the four metric categories for multi-agent evaluation?", "back": "Output metrics (correctness, quality), Process metrics (messages, latency, overhead), Coordination metrics (role clarity, conflict resolution), Resilience metrics (recovery rate, graceful degradation)."}
]'></div>
