---
title: "Agent Evaluation"
tags:
  - genai
  - evaluation
  - agent-evaluation
  - trajectory-evaluation
  - pass-k
  - swe-bench
  - tau-bench
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Agent Evaluation

## TL;DR

Evaluating agents is fundamentally harder than evaluating single-turn models because agents take **multi-step trajectories** through dynamic environments. Standard metrics don't capture trajectory quality — key paradigms include **trajectory evaluation**, **pass^k**, and **step-level grading**. Benchmarks like τ-bench, SWE-bench, and GAIA test different agent capabilities. **LLM-as-judge** can evaluate trajectories but has systematic failure modes. Building an eval harness requires environment seeding, determinism controls, and cost management.

## Intuition

Evaluating an agent is like evaluating an employee's performance review vs. a single exam answer. An exam (single-turn LLM) has one question, one answer, one grade. A performance review (agent evaluation) considers a whole project: Did they complete it? How many mistakes did they make? Did they ask for help when stuck? How long did it take? Did they break anything along the way?

The challenge: unlike an exam, you can't just check the final answer. The agent's *process* matters — a correct result achieved through lucky flukes isn't the same as one achieved through sound reasoning. And a failed result that was 90% correct (failed at the last step) is very different from one that failed at step 1.

## How It Works

### Why Single-Turn Evals Fail for Agents

Single-turn evaluations measure: "Given this input, is the output correct?" Agent evaluations must measure: "Given this task, did the agent accomplish it through a reasonable sequence of actions?"

| Single-Turn Eval | Agent Eval |
|-----------------|------------|
| Input → Output | Task → Trajectory (actions, observations, decisions) |
| Binary correctness | Partial credit, process quality |
| One-shot | Multi-step, error recovery |
| Static input | Dynamic environment (state changes after each action) |
| Cheap to run | Expensive (multiple LLM calls, environment setup) |

A single-turn eval might ask: "What's the capital of France?" An agent eval might ask: "Book a flight from NYC to London, find a hotel, and create a calendar event." The second requires evaluating a 20+ step trajectory where any step can fail.

### Trajectory Evaluation

A trajectory $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ consists of states $s_t$ and actions $a_t$. Trajectory evaluation asks: "Is this trajectory good?"

**Outcome-level grading**: Only check the final state. Did the flight get booked? Did the code pass tests? This is the simplest and most common approach.

$$\text{Score}_{\text{outcome}} = \mathbb{1}[\text{task completed successfully}]$$


**Process-level grading**: Evaluate the quality of the trajectory itself. Was it efficient? Did it avoid unnecessary steps? Did it handle errors gracefully?

$$\text{Score}_{\text{process}} = \alpha \cdot \text{task success} + \beta \cdot \text{efficiency} + \gamma \cdot \text{safety}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Outcome grading is pass/fail: Score_outcome = 1 if the task finished correctly, 0 otherwise.
    Simple but blind to how the agent got there — a lucky brute-force completion scores the
    same as an elegant solution. Process grading adds nuance with a weighted sum: α × success
    (did it work?) + β × efficiency (did it take fewer steps?) + γ × safety (did it avoid
    risky actions?). You tune α, β, γ to match what you care about. Both need an automated
    judge or human annotator to assign the component scores.

**Step-level grading**: Evaluate each individual action. Was this the right tool to call? Was this the right file to edit? This gives fine-grained feedback but is expensive to annotate.

### pass@k vs pass^k

These two metrics measure different things and are often confused:

**pass@k**: "What fraction of problems can be solved by at least one of $k$ attempts?" This measures the model's **capability ceiling** — how good is it at its best?

$$\text{pass@}k = \mathbb{E}_{\text{problems}} \left[ \mathbb{1}[\exists i \in \{1,\ldots,k\}: \text{attempt}_i \text{ succeeds}] \right]$$


To compute without bias: sample $n \geq k$ attempts, count problems where at least one of $n$ attempts succeeded, use the hypergeometric correction:

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$


where $c$ is the number of successful attempts out of $n$.

**pass^k**: "What fraction of problems are solved by **all** $k$ attempts?" This measures **reliability** — how consistent is the model?

$$\text{pass\textasciicircum{}}k = \mathbb{E}_{\text{problems}} \left[ \forall i \in \{1,\ldots,k\}: \text{attempt}_i \text{ succeeds} \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    pass@k asks "can the model solve this at least once in k tries?" — a measure of ceiling.
    The unbiased formula 1 − C(n-c, k)/C(n, k) uses combinatorics: sample n ≥ k attempts,
    c succeed; the probability that all k draws from those n attempts are failures is C(n-c,k)/C(n,k),
    so the complement is the probability of at least one success. pass^k (caret, not @) asks the
    opposite: "does the model succeed on EVERY one of k attempts?" — a measure of reliability.
    High pass@1 with low pass^3 means the model is capable but inconsistent; high pass^k means
    you can trust it in production without retrying.

```mermaid
graph LR
    subgraph passatk["pass@k (capability)"]
        A1["Attempt 1: fail"] 
        A2["Attempt 2: pass ✓"]
        A3["Attempt 3: fail"]
        A1 --> R1["pass@3 = 1\n(at least one passed)"]
        A2 --> R1
        A3 --> R1
    end
    subgraph passhatk["pass^k (reliability)"]
        B1["Attempt 1: pass ✓"]
        B2["Attempt 2: pass ✓"]
        B3["Attempt 3: pass ✓"]
        B1 --> R2["pass^3 = 1\n(all passed)"]
        B2 --> R2
        B3 --> R2
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why the distinction matters**: A model with pass@1 = 30% might have pass@10 = 80% (it often gets it right, just not always). But its pass^3 might be only 5% (rarely gets it right three times in a row). For production deployment, you care about pass^k — the model needs to work reliably, not just occasionally.

### Benchmark Families

| Benchmark | Domain | Environment | Tasks | Key Metric |
|-----------|--------|-------------|-------|------------|
| **τ-bench** | Retail, airline, knowledge | Simulated APIs | 350+ domains (v1.2) | Task success, constraint adherence |
| **SWE-bench** | Software engineering | GitHub repos | 2,294 issues | Resolved issue rate |
| **SWE-bench Pro** | Software engineering (multi-file, cross-repo) | GitHub repos | 500 tasks | Resolved issue rate (harder) |
| **OSWorld** | Full OS (Ubuntu, Windows) | Virtual machines | 369 tasks (v2) | Task success rate |
| **WebArena** | Web applications | Self-hosted websites | 812 tasks | Task completion |
| **VisualWebArena** | Web + visual reasoning | Self-hosted websites | 910 tasks | Task completion (image-heavy) |
| **GAIA** | General assistant | Various tools | 466 questions (v2) | Accuracy (multi-step reasoning) |
| **BFCL v4** | Function calling | Simulated API catalog | 2,000+ test cases | Call accuracy, argument correctness |
| **AgentBench** | OS, DB, web, game | Various | 2,346 tasks | Success rate across environments |
| **MINT** | Multi-turn interaction | Tool use | 70 tasks | Task completion with tools |

**τ-bench** (Tau-bench) is notable for testing **constraint adherence** — not just whether the agent completed the task, but whether it followed business rules (e.g., "don't offer refunds over $100 without manager approval"). This tests safety and policy compliance, not just capability. The current generation (τ-bench v1.2) extends constraint testing to 350+ domains with adversarial edge cases: ambiguous requests, conflicting constraints, and timeout pressure. It's the benchmark most likely to reveal safety failures that simpler agent evals miss.

**BFCL v4** (Berkeley Function Calling Leaderboard v4) is the current standard for tool-use evaluation. It tests parallel function calls with inter-call dependencies, runtime error recovery (the model must retry with corrected arguments on failure), and hallucinated-function detection (the model must refuse to call a function that doesn't exist). V4 added multi-turn scenarios where earlier errors cascade — testing whether the agent recovers or compounds its mistake. A model's BFCL v4 score is the single best predictor of downstream agent task completion.

**SWE-bench Pro** is the harder successor to SWE-bench Verified. Tasks require multi-file edits across a repository, understanding code architecture (not just fixing a single function), and cross-repository changes. SOTA on SWE-bench Pro is ~25% vs. ~60% on SWE-bench Verified, making it the benchmark that still separates top agent systems.

**GAIA v2** adds harder multi-hop reasoning questions that require 8–15 tool calls (v1 averaged 3–5). Questions are designed to test backtracking — the agent must recognize a dead end, abandon it, and try a different approach. This maps directly to the deep research scenario explored in [Design a Deep Research System](../../ml-system-design/genai-case-studies/deep-research-system.md).

### LLM-as-Judge for Trajectories

Using an LLM to evaluate agent trajectories is attractive (cheap, scalable) but has systematic failure modes:

**What LLM judges do well**:
- Check if a task was completed (outcome evaluation)
- Identify obvious errors (wrong tool, infinite loop)
- Compare two trajectories (A/B preference)

**What LLM judges do poorly**:
- **Verify factual claims**: The judge LLM may not know if a web search result is correct
- **Evaluate code correctness**: The judge can't run code — it can only guess if the code looks right
- **Count steps accurately**: LLMs are bad at counting (how many API calls did the agent make?)
- **Resist bias**: Position bias (prefer the first answer), verbosity bias (prefer longer answers), authority bias (prefer confident-sounding answers)
- **Handle long trajectories**: Evaluation quality degrades with trajectory length (>20 steps)

```mermaid
flowchart TD
    Traj["Agent Trajectory\n(20+ steps)"] --> Judge["LLM Judge"]
    Judge --> Score["Score: 4/5"]
    subgraph FailureModes["Known Failure Modes"]
        FB["Position Bias\nPrefers first option"]
        VB["Verbosity Bias\nPrefers longer outputs"]
        FC["Factual Errors\nCan't verify claims"]
        CB["Code Blindness\nCan't run code"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Mitigations**:
- Use structured rubrics (checklist of criteria) instead of free-form evaluation
- Calibrate with human annotations on a subset
- Use multiple judges and average scores
- Pair with automated checks (did the tests pass? was the answer correct?)

### Building an Internal Agent Eval Harness

An internal eval harness needs:

**1. Environment seeding**: Every eval run must start from the same state. For coding agents: reset the git repo to a clean state. For web agents: reset the database. For OS agents: restore the VM snapshot.

```python
# Environment seeding pseudocode
def setup_eval_environment(task_id: str):
    env = load_snapshot(task_id)  # Pre-configured VM/container
    env.reset()  # Restore to clean state
    env.seed(random_seed=42)  # Deterministic randomness
    return env
```

**2. Determinism**: LLM inference is stochastic. Options:
- Temperature = 0 for eval runs (greedy decoding)
- Fix the random seed for sampling
- Run multiple trials and report pass@k and pass^k

**3. Cost management**: Agent evals are expensive (10-50 LLM calls per task). Strategies:
- Cache LLM responses for deterministic evals
- Use cheaper models for grading (GPT-4o-mini instead of GPT-4o)
- Parallelize eval runs across tasks
- Run a "smoke test" subset before the full eval

**4. Metrics infrastructure**:

```python
@dataclass
class EvalResult:
    task_id: str
    success: bool
    trajectory_length: int
    total_tokens: int
    wall_time_seconds: float
    tool_calls: int
    error_messages: list[str]
    step_scores: list[float]  # per-step quality scores

def aggregate_results(results: list[EvalResult]) -> dict:
    return {
        "pass@1": sum(r.success for r in results) / len(results),
        "avg_trajectory_length": sum(r.trajectory_length for r in results) / len(results),
        "avg_tokens": sum(r.total_tokens for r in results) / len(results),
        "avg_wall_time": sum(r.wall_time_seconds for r in results) / len(results),
        "error_rate": sum(1 for r in results if r.error_messages) / len(results),
    }
```

### Online Evaluation: A/B Testing for Agents

In production, agent evaluation shifts from benchmarks to live metrics:

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Task success rate** | Did the user's request get fulfilled? | >80% |
| **Human escalation rate** | How often does the agent give up and ask a human? | <20% |
| **User satisfaction** | Post-interaction rating | >4.0/5.0 |
| **Latency** | Time to complete the task | Depends on task |
| **Cost per task** | LLM + tool call costs | <$0.50 |
| **Error rate** | Actions that failed or caused harm | <5% |

**A/B testing for agents**: Split traffic between agent versions. Compare task success, escalation rate, and user satisfaction. Key challenge: agent tasks are high-variance (a complex task might take 5 steps or 50), so you need large sample sizes.

**Human escalation rate** is the most underrated metric. A low escalation rate with high success = the agent is autonomous and reliable. A high escalation rate = the agent is unsure and defers to humans (safe but less useful). The sweet spot depends on the cost of errors.

## Key Equations

**pass@k (unbiased estimator)**:

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$


where $n$ is total samples, $c$ is successful samples, $k$ is samples to consider.

???+ eli5 "🧸 Explain Like I'm 5"
    pass@k asks: if you make k attempts, what's the chance at least one succeeds? Imagine taking a test 20 times and passing 8 of them. If you submit only 3 attempts, what are the odds at least one passes? The formula works backward — first it finds the chance that all 3 chosen attempts fail, using combinations to pick 3 failures out of the 12, then subtracts from 1. So pass@k measures best-case capability: how likely the model lands a win somewhere among k tries, rather than how steadily it succeeds.

**pass^k**:

$$\text{pass\textasciicircum{}}k = \left(\text{pass@1}\right)^k$$


(approximation when trials are independent; exact computation requires $c = n$ out of $n$ samples)

**Trajectory success with step reliability $p$**:

$$P(\text{trajectory success}) = p^L$$


where $L$ is the trajectory length. For $p = 0.95$ and $L = 20$: $0.95^{20} \approx 36\%$.

???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is that small per-step slips multiply into big end-to-end failures. Picture a relay race of L runners, each handing off cleanly with probability p = 0.95. The whole race succeeds only if every handoff is perfect, so the trajectory's success probability is p^L. With 20 runners that's 0.95^20 ≈ 36% — a chain that looks reliable step by step can still fail two times in three. This is why long agent runs are hard to evaluate: each step may be 95% safe, yet the full task succeeds only about a third of the time.

**Cost per eval**:

$$\text{Cost} = \sum_{t=1}^{T} \left( c_{\text{in}} \cdot n_{\text{in},t} + c_{\text{out}} \cdot n_{\text{out},t} \right) + \text{env cost}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, this formula defines the score the system tries to improve. Better behavior lowers the penalty or raises the reward, while worse behavior pushes the score in the wrong direction. The extra pieces tell the model which tradeoff matters most.


The total evaluation cost accounts for all input and output tokens plus the environment execution cost.

## Code Implementation

### Trajectory Evaluator

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class AgentStep:
    action: str
    tool: str
    input: dict
    output: Any
    success: bool
    tokens_used: int

@dataclass
class AgentTrajectory:
    task_id: str
    task_description: str
    steps: list[AgentStep] = field(default_factory=list)
    final_result: Any = None
    completed: bool = False

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens_used for s in self.steps)

    @property
    def success_rate(self) -> float:
        if not self.steps:
            return 0.0
        return sum(s.success for s in self.steps) / len(self.steps)


class TrajectoryEvaluator:
    """Evaluate agent trajectories at outcome and step level."""

    def evaluate_outcome(self, trajectory: AgentTrajectory, ground_truth: Any) -> dict:
        """Evaluate whether the task was completed successfully."""
        return {
            "task_success": self._check_completion(trajectory, ground_truth),
            "trajectory_length": len(trajectory.steps),
            "total_tokens": trajectory.total_tokens,
            "step_success_rate": trajectory.success_rate,
        }

    def evaluate_process(self, trajectory: AgentTrajectory) -> dict:
        """Evaluate the quality of the agent's process."""
        scores = {}

        # Efficiency: did the agent take a reasonable number of steps?
        scores["efficiency"] = min(1.0, 10.0 / max(len(trajectory.steps), 1))

        # Error recovery: did the agent recover from failures?
        error_indices = [i for i, s in enumerate(trajectory.steps) if not s.success]
        if error_indices:
            recovered = sum(
                1 for i in error_indices
                if i + 1 < len(trajectory.steps) and trajectory.steps[i + 1].success
            )
            scores["error_recovery"] = recovered / len(error_indices)
        else:
            scores["error_recovery"] = 1.0  # No errors to recover from

        # Loop detection: did the agent repeat itself?
        scores["no_loops"] = 1.0 if not self._detect_loops(trajectory) else 0.5

        return scores

    def _check_completion(self, trajectory: AgentTrajectory, ground_truth: Any) -> bool:
        """Check if the trajectory achieves the task goal."""
        # In practice: compare final_result with ground_truth
        # Could use exact match, fuzzy match, or LLM-as-judge
        return trajectory.completed

    def _detect_loops(self, trajectory: AgentTrajectory, window: int = 3) -> bool:
        """Detect if the agent is repeating the same actions."""
        steps = trajectory.steps
        if len(steps) < window * 2:
            return False
        for i in range(len(steps) - window):
            pattern = [(s.tool, str(s.input)) for s in steps[i:i + window]]
            for j in range(i + window, len(steps) - window + 1):
                candidate = [(s.tool, str(s.input)) for s in steps[j:j + window]]
                if pattern == candidate:
                    return True
        return False
```

### pass@k and pass^k Calculator

```python
import math
from itertools import combinations

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased estimator for pass@k.
    n: total number of samples
    c: number of correct samples
    k: k in pass@k
    """
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(results: list[list[bool]]) -> float:
    """
    Compute pass^k: fraction of problems where ALL k trials succeed.
    results: list of lists, where results[i][j] = success of problem i, trial j
    """
    k = len(results[0]) if results else 0
    all_pass = sum(1 for trials in results if all(trials))
    return all_pass / len(results) if results else 0.0


# Example: 100 problems, 5 trials each
import random
random.seed(42)

# Simulate: each problem has a 40% per-trial success rate
n_problems = 100
n_trials = 5
per_trial_rate = 0.4

results = [
    [random.random() < per_trial_rate for _ in range(n_trials)]
    for _ in range(n_problems)
]

# Compute metrics
for k in range(1, n_trials + 1):
    # pass@k: average over problems
    avg_pass_at_k = sum(
        pass_at_k(n_trials, sum(trials), k) for trials in results
    ) / n_problems

    # pass^k: fraction where all k succeed
    p_hat_k = pass_hat_k([trials[:k] for trials in results])

    print(f"k={k}: pass@k={avg_pass_at_k:.3f}, pass^k={p_hat_k:.3f}")
```

### LLM-as-Judge with Structured Rubric

```python
def llm_judge_trajectory(
    llm_client,
    trajectory: AgentTrajectory,
    rubric: list[dict],
) -> dict:
    """
    Evaluate a trajectory using an LLM judge with a structured rubric.
    rubric: list of {"criterion": str, "weight": float}
    """
    # Format trajectory for the judge
    trajectory_text = "\n".join(
        f"Step {i+1}: {s.tool}({s.input}) -> {'success' if s.success else 'failed'}: {str(s.output)[:200]}"
        for i, s in enumerate(trajectory.steps)
    )

    rubric_text = "\n".join(
        f"- {r['criterion']} (weight: {r['weight']})"
        for r in rubric
    )

    prompt = f"""Evaluate this agent trajectory for the task: "{trajectory.task_description}"

Trajectory:
{trajectory_text}

Rubric (score each 0-1):
{rubric_text}

Output JSON: {{"scores": {{"criterion_name": score, ...}}, "total": weighted_sum, "explanation": "brief rationale"}}"""

    response = llm_client.chat(messages=[{"role": "user", "content": prompt}])

    # Parse and return structured scores
    import json
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {"scores": {}, "total": 0, "explanation": "Failed to parse judge output"}
```

## Interview Angle

- **"How do you evaluate an agent system?"** — Multi-level evaluation: (1) Outcome-level — did the task succeed? (2) Process-level — was the trajectory efficient, safe, and correct? (3) Step-level — was each action appropriate? Use automated checks (tests, assertions) for correctness and LLM-as-judge for process quality. Calibrate with human annotations. Report pass@k (capability ceiling) and pass^k (reliability). For production: track task success, human escalation rate, and cost.
- **"What's the difference between pass@k and pass^k?"** — pass@k measures capability: "can the model solve this problem in at least one of $k$ attempts?" pass^k measures reliability: "does the model solve this problem in all $k$ attempts?" A model with pass@1 = 30% might have pass@10 = 80% but pass^3 = 5%. For production, you need pass^k — the model must work reliably, not just occasionally.
- **"How do you use LLM-as-judge for agent evaluation?"** — Use structured rubrics (checklist of criteria) instead of free-form evaluation. Calibrate with human annotations on a subset. Use multiple judges and average scores. Pair with automated checks (did the tests pass? was the answer correct?). Watch for failure modes: position bias, verbosity preference, inability to verify factual claims, and poor performance on long trajectories.
- **"Design an internal agent evaluation harness"** — Components: (1) Environment seeding — reset to clean state for each eval run. (2) Determinism — fix random seeds, use temperature=0 for eval. (3) Task registry — curated tasks with ground truth. (4) Metrics — task success, trajectory length, token cost, error rate, step-level accuracy. (5) Reporting — dashboards with pass@k, pass^k, cost breakdown, error analysis. (6) CI integration — run eval suite on every model/harness change.
- **"How do you A/B test agents in production?"** — Split traffic between agent versions. Compare: task success rate, human escalation rate, user satisfaction, latency, and cost per task. Key challenge: agent tasks are high-variance (complex tasks take 5-50 steps), so you need large sample sizes and stratification by task complexity. Use human escalation rate as the primary safety metric — a version that escalates less but fails more is worse.
- **"What makes agent evaluation fundamentally harder than LLM evaluation?"** — Three reasons: (1) Multi-step trajectories — a single-turn eval is binary (correct/incorrect), but a trajectory can be partially correct. (2) Dynamic environments — the agent's actions change the state, making reproducibility harder. (3) Process matters — two agents that reach the same outcome via different trajectories may have very different reliability and safety profiles.

## Common Mistakes

- **Using single-turn metrics for agents**: BLEU, ROUGE, and single-turn accuracy don't capture trajectory quality. An agent that produces a perfect final answer but takes 50 steps and makes 10 errors along the way is worse than one that takes 5 steps.
- **Confusing pass@k with pass^k**: pass@k = 80% doesn't mean the model works 80% of the time — it means 80% of problems are solvable by at least one of $k$ attempts. The per-trial success rate might be much lower. Always report both.
- **Not seeding environments**: If the eval environment isn't reset between runs, results aren't reproducible. The agent's previous run might have modified the database, file system, or API state.
- **Over-relying on LLM-as-judge**: LLM judges have systematic biases (verbosity preference, position bias) and can't verify factual claims or run code. Always pair with automated checks.
- **Ignoring cost in evaluations**: An agent that achieves 50% success but costs $10 per task is less useful than one that achieves 40% at $0.50 per task. Report cost alongside accuracy.
- **Evaluating only on easy tasks**: If your eval suite is too easy, you'll get high scores that don't transfer to production. Include edge cases, ambiguous tasks, and tasks that require error recovery.

## Connections

- **→ [Coding Agents](../agentic-systems/coding-agents.md)**: SWE-bench is the primary benchmark for coding agents; the verification loop (tests as feedback) is the canonical example of automated agent evaluation.
- **→ [Computer-Use Agents](../agentic-systems/computer-use-agents.md)**: OSWorld and WebArena are the benchmarks; trajectory evaluation methods apply directly to GUI automation tasks.
- **→ [LLM Evaluation Frameworks](llm-evaluation-frameworks.md)**: Agent evaluation builds on LLM eval foundations (metrics, benchmarks, human annotation) but adds trajectory and environment complexity.
- **→ [Human Evaluation](human-evaluation.md)**: Human annotation remains essential for calibrating automated agent evaluators and evaluating subjective quality.
- **→ [Benchmarks](benchmarks.md)**: General benchmark design principles apply; agent-specific benchmarks add environment simulation and trajectory evaluation.
- **→ [Video Generation & World Models](../multimodal/video-generation-world-models.md)**: World models can serve as simulation environments for agent evaluation, providing reproducible test scenarios.
- **→ [Deep Research System](../../ml-system-design/genai-case-studies/deep-research-system.md)**: Deep research agents (multi-hop, backtracking, parallel sub-agents) push agent evaluation beyond single-trajectory grading into rubric-based report assessment, citation verification, and comprehensiveness scoring. The evaluation methodology for deep research is a superset of standard agent evaluation — it adds fact-checking and source-credibility dimensions that most agent benchmarks don't test.
- **→ [Reasoning RL](../reasoning/reasoning-rl.md)**: RL-trained reasoning models and agent evaluation share trajectory-level metrics — assessing multi-step decision quality, not just final answer accuracy.
- **→ [Multi-Agent Orchestration](../agentic-systems/multi-agent-orchestration.md)**: Evaluating multi-agent systems adds coordination metrics — communication efficiency, delegation accuracy, and conflict resolution.

## Knowledge Check

??? question "Why can't you evaluate agents with the same metrics used for single-turn LLMs?"
    Single-turn metrics (BLEU, ROUGE, accuracy) evaluate one input-output pair. Agents produce multi-step trajectories where: (1) partial progress matters (90% of steps correct but failed at the end), (2) the process matters (efficient vs. wasteful trajectories), (3) the environment changes after each action (dynamic state), and (4) error recovery is important (did the agent fix its own mistakes?). These dimensions are invisible to single-turn metrics.

??? question "What's the difference between pass@k and pass^k, and why does it matter?"
    pass@k = "fraction of problems solvable by at least one of $k$ attempts" (measures capability ceiling). pass^k = "fraction of problems solved by all $k$ attempts" (measures reliability). A model with pass@1 = 30% might have pass@10 = 80% but pass^3 = 5%. For production deployment, pass^k matters — you need consistent reliability, not occasional success.

??? question "What are the main failure modes of LLM-as-judge for trajectory evaluation?"
    (1) Verbosity bias — prefers longer, more detailed outputs regardless of correctness. (2) Position bias — prefers the first option when comparing. (3) Factual blindness — can't verify if a web search result or code output is actually correct. (4) Counting failures — bad at counting steps or measuring precise quantities. (5) Long-trajectory degradation — evaluation quality drops as trajectories get longer (>20 steps).

??? question "What does an internal agent eval harness need?"
    (1) Environment seeding — reset to clean state for reproducibility. (2) Determinism — fix random seeds, use temperature=0. (3) Task registry — curated tasks with ground truth and difficulty labels. (4) Multi-level metrics — outcome success, trajectory quality, step accuracy, cost. (5) CI integration — run on every model/harness change. (6) Cost management — cache responses, parallelize runs, use cheaper models for grading.

??? question "How do you A/B test agents in production?"
    Split traffic between agent versions. Compare: task success rate (primary), human escalation rate (safety), user satisfaction (quality), latency (UX), and cost per task (economics). Stratify by task complexity — agent tasks are high-variance, so simple tasks and complex tasks should be analyzed separately. Use human escalation rate as the safety signal — a version that escalates less but fails more is worse. Need large sample sizes due to trajectory variance.

<div class="flashcard-deck" data-deck-id="agent-evaluation" data-cards='[{"front": "Why is evaluating AI agents fundamentally different from evaluating single-turn LLMs?", "back": "Agents operate over multiple turns, use tools, and have memory. Evaluation must capture task completion rate, tool-use correctness, error recovery, efficiency, and safety across long trajectories rather than just per-response quality."}, {"front": "What is a trajectory-level evaluation metric for agents?", "back": "Trajectory-level metrics assess the entire sequence of actions an agent takes to complete a task, measuring success rate (task completion), path efficiency (number of steps), and robustness (ability to recover from errors)."}, {"front": "What is the role of a benchmark sandbox for agent evaluation?", "back": "A benchmark sandbox provides a controlled, isolated environment where agents interact with simulated tools, APIs, and web pages. It enables reproducible evaluation without affecting real systems and allows measuring unsafe actions safely."}, {"front": "How can agent evaluations measure safety and alignment?", "back": "By tracking side-effect metrics: number of unauthorized tool calls, data leakage events, prompt injection susceptibility, deviation from instructions, and actions that require human override. These supplement task-completion metrics."}, {"front": "What is agent self-evaluation and how reliable is it?", "back": "Self-evaluation asks the agent to rate its own performance. It is generally unreliable due to overconfidence and misalignment, but can be useful as a supplementary signal when combined with external verification and human judgment."}, {"front": "What are some key agent evaluation frameworks?", "back": "AGENTBENCH, GAIA, SWE-bench, WebArena, and VisualWebArena provide standardized environments and tasks for evaluating agent capabilities across web navigation, coding, tool use, and real-world scenarios."}]'></div>

