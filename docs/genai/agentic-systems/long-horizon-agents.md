---
title: "Long-Horizon Agents"
tags:
  - agentic-systems
  - autonomous-systems
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Long-Horizon Agents

## TL;DR

Long-horizon agents operate over thousands of steps — hours or days of autonomous execution — where each decision compounds on the last. METR (Model Evaluation and Threat Research) evaluations measure task completion rate, efficiency, and recovery over extended trajectories. STaR (Self-Taught Reasoner) bootstraps reasoning by having the model generate rationales for correct answers and fine-tuning on them; V-STaR adds a value function to filter low-quality rationales. The hard problems are credit assignment over long sequences, maintaining goal coherence across context-window limits, and recovering from intermediate failures without human intervention.

**Interview key**: Design a long-horizon agent that can debug a misconfigured server — it'll need planning, self-correction, and checkpointing across 50+ steps.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're baking a complicated cake with 50 steps. You don't run all 50 steps at once — you check after each one. Is the batter lumpy? Fix it. Is the oven preheated? Wait. Long-horizon agents do the same thing: they plan the whole recipe, then execute step by step, checking and fixing as they go. The hard part is remembering what you already did and not adding the eggs twice.

---

## Intuition — The Marathon Analogy

A 100-meter dash is a short-horizon task: sprint, finish, done. A marathon is a long-horizon task — 42 kilometers, hours of running, dozens of decisions about pacing, hydration, and terrain. You can't plan every stride in advance. You set a high-level goal (finish in under 4 hours), break it into phases (first 10K, second 10K, half-marathon point), and adjust your pacing based on how you feel.

Long-horizon agents face the same challenge. A research agent tasked with "write a literature review on RAG systems" can't pre-plan every search query and note. It must: decompose the task into phases (search → read → synthesize → draft), execute each phase, check intermediate results, and replan when it hits dead ends. The difference from short-horizon agents is that a single bad decision early in the trajectory can cascade — a wrong research direction wastes 50 subsequent steps.

```mermaid
flowchart TD
    subgraph Plan["Long-Horizon Planning"]
        P1["Decompose goal into subgoals"]
        P2["Create dependency graph"]
        P3["Estimate resources per subgoal"]
    end

    subgraph Execute["Step-by-Step Execution"]
        E1["Execute next action"]
        E2["Check intermediate result"]
        E3["Score progress toward goal"]
    end

    subgraph Adapt["Adaptation & Recovery"]
        A1["Detect deviation from plan"]
        A2["Replan or backtrack"]
        A3["Update remaining plan"]
    end

    Plan --> Execute
    Execute --> Adapt
    Adapt -->|"revised plan"| Execute
    Adapt -->|"goal complete"| Final["Final Output"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Deep Dive

### 1. METR Evaluation

METR (formerly ARC Evals) designs evaluations that measure agents over extended, realistic tasks. The core insight: benchmarks that test single-turn or few-turn responses don't capture the failure modes of long-horizon agents — goal drift, compounding errors, and inefficient exploration.

**METR Key Metrics:**

| Metric | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| Task Completion Rate | Did the agent finish the task? | Binary success/failure over realistic scenarios |
| Efficiency | Steps or tokens used vs. optimal | Unnecessary exploration wastes resources |
| Recovery Rate | Success after an intermediate failure | The agent must self-correct without human help |
| Goal Coherence | Does the final output match the original goal? | Agents drift from the objective over long trajectories |
| Robustness | Performance across task variations | Generalization, not memorization |

```mermaid
flowchart LR
    subgraph METR["METR Evaluation Loop"]
        T1["Task Definition"] --> T2["Agent Execution\n(100-1000 steps)"]
        T2 --> T3["Human or Automated Scoring"]
        T3 --> T4["Feedback & Metrics"]
        T4 -->|"failure analysis"| T1
    end

    subgraph TypicalTask["Typical Task"]
        Task["Set up a CI/CD pipeline:\n1. Create GitHub Actions workflow\n2. Configure Docker build\n3. Set up testing\n4. Deploy to staging\n5. Verify deployment"]
    end

    T1 --> TypicalTask

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why METR matters for interviews**: Interviewers ask about evaluation design. Know that METR tasks take 30 minutes to 8 hours of agent time, that they measure process (efficiency, recovery) not just outcome (completion), and that human baseline comparisons are part of the methodology.

### 2. STaR: Self-Taught Reasoner

STaR addresses a chicken-and-egg problem in training reasoning: you need reasoning traces to train reasoning, but the model doesn't know how to reason yet. STaR's insight: let the model generate its own rationales, keep the ones that lead to correct answers, and fine-tune on those.

```mermaid
flowchart TD
    subgraph STaR["STaR Loop"]
        Q["Question"] --> M["Model generates rationale + answer"]
        M --> Check{"Answer correct?"}
        Check -->|"Yes"| Keep["Keep rationale in training set"]
        Check -->|"No"| Hint["Provide hint"]
        Hint --> M2["Model retries with hint"]
        M2 --> Check2{"Answer correct?"}
        Check2 -->|"Yes"| Keep
        Check2 -->|"No"| Discard["Discard"]
        Keep --> Train["Fine-tune on kept rationales"]
        Train -->|"improved model"| M
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

The key equations for STaR: Given a model $M_\theta$, a question $q$, and a ground-truth answer $a^*$, the model generates a rationale $r$ and answer $a$:

$$r, a \sim M_\theta(\cdot \mid q)$$

<!-- eli5-skip: explained in prose above -->

Keep the pair $(q, r)$ only if $a = a^*$. The fine-tuning loss is the standard language modeling loss on the kept rationales:

$$\mathcal{L}(\theta) = -\mathbb{E}_{(q, r) \in \mathcal{D}_{\text{kept}}} \left[ \log P_\theta(r \mid q) \right]$$

<!-- eli5-skip: explained in prose above -->

Read this as: the loss only sees rationales that actually led to correct answers. The model learns to reproduce reasoning patterns that work.

| Symbol | Meaning |
|--------|---------|
| $M_\theta$ | language model with parameters $\theta$ |
| $q$ | input question |
| $a^*$ | ground-truth answer |
| $r$ | model-generated rationale (chain of thought) |
| $\mathcal{D}_{\text{kept}}$ | filtered dataset of correct (question, rationale) pairs |

**Mini-example:** You ask the model "What is 23 × 47?" It generates: "20 × 47 = 940, 3 × 47 = 141, 940 + 141 = 1081." The answer 1081 is correct — keep this rationale. Next question: "What is 156 / 12?" The model generates "156 / 10 = 15.6, 156 / 2 = 78..." — the answer is wrong, so discard this rationale. After 10,000 such steps, the model has learned to generate the reasoning patterns that reliably produce right answers.

???+ eli5 "🧸 Explain Like I'm 5"
    STaR is like teaching a kid math by having them show their work. You ask: "What's 5 + 3?" The kid writes: "I count 5 fingers, then 3 more fingers, that's 8." Correct! You put that in a "good work" pile. Next: "What's 7 + 4?" The kid writes: "7 + 4 = 10 because 7 + 3 = 10." Wrong! You don't save that one. After enough rounds, the kid gets good at showing work the right way, because they only practiced the work that was correct.

### 3. V-STaR: Value-Guided STaR

V-STaR extends STaR with a value function that scores rationale quality, even when the final answer is correct. Not all correct rationales are good — some have reasoning errors that happen to lead to the right answer (lucky guesses). V-STaR trains a verifier to score rationales and filters by score, not just by answer correctness.

V-STaR trains a value model $V_\phi(r \mid q)$ that predicts whether a rationale $r$ will lead to the correct answer. The training data: generate multiple rationales per question, label each with whether it produced the correct answer, and train $V_\phi$ as a binary classifier:

$$\mathcal{L}_{\text{value}}(\phi) = -\mathbb{E}_{(q, r, y)} \left[ y \log V_\phi(r \mid q) + (1 - y) \log(1 - V_\phi(r \mid q)) \right]$$

<!-- eli5-skip: explained in prose above -->

Here $y = 1$ if the rationale led to the correct answer, $y = 0$ otherwise. At inference time, sample $K$ rationales, score each with $V_\phi$, and fine-tune on the highest-scoring ones.

| Symbol | Meaning |
|--------|---------|
| $V_\phi$ | value/verifier model with parameters $\phi$ |
| $y$ | binary label: did this rationale produce the correct answer? |
| $K$ | number of rationales sampled per question |

**V-STaR vs. STaR trade-off:** STaR is simpler — filter by answer correctness only. V-STaR adds the verifier overhead but filters out "lucky" rationales where the reasoning is wrong but the answer happens to be right. If you have compute for a verifier, V-STaR produces better reasoning models. If you're constrained, STaR's simplicity wins.

???+ eli5 "🧸 Explain Like I'm 5"
    Remember the kid from before? Sometimes the kid gets the right answer by accident — they write wrong work but somehow land on 8. A lucky guess. V-STaR adds a teacher who checks the work, not just the answer. The teacher says: "You got 8 right, but your counting was wrong. That work doesn't go in the 'good work' pile." Only the truly good work — right answer AND right reasoning — makes the cut.

### 4. Long-Horizon Planning Architecture

A production long-horizon agent combines planning, execution, and adaptation into a loop:

```mermaid
flowchart TD
    subgraph Planner["Planner Module"]
        DEC["Decompose goal into subgoals"]
        DEP["Create dependency graph"]
        EST["Estimate resources per subgoal"]
        PRI["Prioritize subgoals"]
    end

    subgraph Executor["Executor Module"]
        SEL["Select next actionable subgoal"]
        ACT["Execute action (tool call / LLM call)"]
        OBS["Observe result"]
        VER["Verify subgoal completion"]
    end

    subgraph Monitor["Monitor Module"]
        CHK["Check goal coherence"]
        DET["Detect deviations"]
        COST["Track cost & steps"]
        CHECKP["Create checkpoint"]
    end

    subgraph Adapt["Adaptation"]
        REPLAN["Trigger replanning"]
        BACKTRACK["Backtrack to last checkpoint"]
        UPDATE["Update remaining plan"]
    end

    Planner --> Executor
    Executor --> Monitor
    Monitor -->|"on track"| Executor
    Monitor -->|"deviation detected"| Adapt
    Adapt -->|"revised plan"| Executor
    Adapt -->|"goal complete"| DONE["Complete"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key design decisions:**

- **Checkpoint frequency**: Too frequent costs tokens (store state); too rare wastes work on replay. Rule of thumb: checkpoint after every subgoal completion, not after every action.
- **Replanning trigger**: Detect when progress stalls (no subgoal completed in N steps), or when an action produces an unexpected result.
- **Goal coherence check**: Every N steps, ask the LLM: "Does the current trajectory still align with the original goal?" If not, replan from the current state.

---

## Code Implementation

### STaR Training Loop

```python
import json
from typing import Callable
from dataclasses import dataclass, field

@dataclass
class STARConfig:
    model: Callable  # LLM client with .generate(prompt) -> str
    verifier: Callable | None = None  # Optional for V-STaR
    num_iterations: int = 5
    rationales_per_question: int = 4
    max_retries_with_hints: int = 2

class STARReasoner:
    def __init__(self, config: STARConfig):
        self.config = config
        self.training_data = []

    def generate_rationale(self, question: str, hint: str | None = None) -> tuple[str, str]:
        prompt = f"Question: {question}\n"
        if hint:
            prompt += f"Hint: {hint}\n"
        prompt += "Think step by step, then give the final answer."
        response = self.config.model(prompt)
        return self._parse_response(response)

    def _parse_response(self, response: str) -> tuple[str, str]:
        """Split response into rationale and answer."""
        parts = response.rsplit("Answer:", 1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()
        return response.strip(), response.strip()

    def _check_answer(self, answer: str, ground_truth: str) -> bool:
        return answer.strip().lower() == ground_truth.strip().lower()

    def _verifier_score(self, question: str, rationale: str) -> float:
        if self.config.verifier is None:
            return 1.0  # No verifier = all rationales pass
        return self.config.verifier(question, rationale)

    def train_step(self, questions_and_answers: list[tuple[str, str]]):
        kept = []
        for question, ground_truth in questions_and_answers:
            best_rationale = None
            best_score = -1.0

            for _ in range(self.config.rationales_per_question):
                rationale, answer = self.generate_rationale(question)
                correct = self._check_answer(answer, ground_truth)

                if correct and self.config.verifier:
                    score = self._verifier_score(question, rationale)
                elif correct:
                    score = 0.5
                else:
                    score = 0.0

                if score > best_score:
                    best_score = score
                    best_rationale = rationale

            # STaR: retry with hints if answer was wrong
            if best_score == 0.0:
                for attempt in range(self.config.max_retries_with_hints):
                    hint = f"Your previous attempt was incorrect. Try a different approach."
                    rationale, answer = self.generate_rationale(question, hint)
                    correct = self._check_answer(answer, ground_truth)
                    if correct:
                        best_rationale = rationale
                        best_score = 1.0 if not self.config.verifier else self._verifier_score(question, rationale)
                        break

            if best_score > 0.3:  # Quality threshold
                kept.append({"question": question, "rationale": best_rationale, "score": best_score})

        self.training_data.extend(kept)
        return len(kept)

    def get_training_set(self) -> list[dict]:
        return self.training_data
```

### Long-Horizon Agent with LangGraph

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Literal
import operator
from datetime import datetime

class LongHorizonState(TypedDict):
    goal: str
    plan: list[dict]               # List of subgoals with status
    current_step: int
    trajectory: Annotated[list, operator.add]  # Full action log
    checkpoints: list              # Saved states for rollback
    errors: int
    max_errors: int
    goal_coherence_checks: int

def planner(state: LongHorizonState) -> dict:
    """Decompose goal into subgoals."""
    subgoals = call_llm(
        system="Decompose the following goal into 3-8 subgoals. "
               "Each subgoal must be independently verifiable.",
        user=f"Goal: {state['goal']}\nOutput as numbered list."
    )
    parsed = parse_subgoals(subgoals)
    return {"plan": [{"description": sg, "status": "pending"} for sg in parsed],
            "current_step": 0}

def executor(state: LongHorizonState) -> dict:
    """Execute the current pending subgoal."""
    current = state["plan"][state["current_step"]]
    result = call_llm(
        system=f"Execute this subgoal: {current['description']}",
        tools=[web_search, python_repl, file_editor]
    )
    updated_plan = list(state["plan"])
    updated_plan[state["current_step"]] = {
        **current,
        "status": "completed" if result["success"] else "failed",
        "result": result["output"]
    }
    new_step = state["current_step"] + 1
    return {"plan": updated_plan, "current_step": new_step,
            "trajectory": [{"step": state["current_step"], "action": result}]}

def monitor(state: LongHorizonState) -> dict:
    """Check goal coherence and detect failures."""
    if state["current_step"] > 0 and state["current_step"] % 3 == 0:
        coherence = call_llm(
            system="Does the current trajectory still align with the original goal? "
                   "Answer YES or NO, with a one-sentence reason.",
            user=f"Goal: {state['goal']}\nTrajectory so far: {state['trajectory']}"
        )
        state["goal_coherence_checks"] += 1
        if "NO" in coherence[:5].upper():
            return {"errors": state["errors"] + 1}
    return {}

def router(state: LongHorizonState) -> Literal["executor", "planner", "__end__"]:
    if state["current_step"] >= len(state["plan"]):
        return "__end__"
    if state["errors"] > state["max_errors"]:
        return "planner"  # Replan from current state
    return "executor"

graph = StateGraph(LongHorizonState)
graph.add_node("planner", planner)
graph.add_node("executor", executor)
graph.add_node("monitor", monitor)

graph.set_entry_point("planner")
graph.add_edge("planner", "executor")
graph.add_edge("executor", "monitor")
graph.add_conditional_edges("monitor", router)

app = graph.compile()

result = app.invoke({
    "goal": "Set up a CI/CD pipeline for a Python package with GitHub Actions",
    "plan": [],
    "current_step": 0,
    "trajectory": [],
    "checkpoints": [],
    "errors": 0,
    "max_errors": 3,
    "goal_coherence_checks": 0
})
```

---

## Interview Angle

**Q: How does METR evaluate long-horizon agents differently from standard benchmarks?**

A: Standard benchmarks test single-turn or few-turn accuracy. METR tasks take 30 minutes to 8 hours of agent time across 100–1000 steps. They measure efficiency (steps to completion), recovery (success after failure), and goal coherence (does the agent drift from the original objective). The evaluation includes human baselines and tests robustness across task variations.

**Q: What problem does STaR solve in training reasoning models?**

A: The bootstrapping problem: you need reasoning traces to train reasoning, but the model can't reason initially. STaR has the model generate rationales, filters to those producing correct answers, and fine-tunes on them. Over iterations, the model learns to generate effective reasoning patterns.

**Q: How does V-STaR improve on STaR?**

A: STaR filters by answer correctness only — lucky guesses with bad reasoning pass through. V-STaR trains a verifier that scores rationale quality independently. The verifier filters out rationales where the reasoning is wrong but the answer happens to be right.

**Q: Walk me through a long-horizon agent recovering from a failure.**

A: Three-stage approach: (1) detect — the monitor identifies that progress has stalled or the output doesn't match the expected subgoal result; (2) diagnose — the agent analyzes the failure, determines if it's a local error (retry the step) or a planning error (replan); (3) recover — either backtrack to the last checkpoint and retry, or replan from the current state. Checkpoint frequency is the key trade-off: more checkpoints mean less wasted work but higher token cost.

**Q: How do you prevent goal drift over long trajectories?**

A: Periodic coherence checks: every N steps, ask the LLM to compare the current trajectory against the original goal. If drift is detected, flag for replanning. Additionally, store the original goal in a separate, immutable section of the prompt that the agent cannot modify.

**Q: What's the credit assignment problem in long-horizon agents and how do you address it?**

A: When a 500-step trajectory fails, which step caused it? The error might have happened at step 50 but only manifests at step 450. Solutions: dense reward signals (check subgoal completion at each step), reward shaping (partial credit for intermediate progress), and trajectory replay (re-run segments to isolate the failure point).

---

## Common Mistakes

!!! warning "Watch Out"
    - **Assuming short-horizon eval predicts long-horizon performance**: A model that scores 95% on single-turn QA can fail catastrophically on 500-step tasks. Long-horizon failure modes (goal drift, compounding errors) don't appear in short benchmarks.
    - **No checkpointing**: A crash at step 400 of 500 means starting over. Implement periodic state persistence — serialize the plan, trajectory, and intermediate results.
    - **Over-planning**: A 50-subgoal plan created upfront is guaranteed to be wrong after the first few failures. Plan 3–5 steps ahead, execute, observe, then replan.
    - **Ignoring cost accumulation**: 500 steps at $0.01/step = $5 per task. For evaluation at scale, costs explode. Track cost per task and implement cost budgets per trajectory.
    - **Using STaR without answer verification**: If your verifier is weak, STaR trains on incorrect rationales. The model learns to produce fluent but wrong reasoning. Always validate the ground-truth answer check.
    - **No failure mode taxonomy**: Not all failures are equal. Classify: recoverable (retry the API call), replanable (change the approach), fatal (task impossible). Handle each class differently.

---

## Connections

- **[Agent Evaluation](../evaluation/agent-evaluation.md)**: METR-style evaluation is covered in depth. Long-horizon evaluation adds trajectory-level metrics beyond accuracy.
- **[Reasoning RL](verbal-rl-reflexion.md)**: STaR and V-STaR are reasoning-bootstrapping techniques. Reflexion extends this with verbal self-reflection and RL-based improvement.
- **[Plan-and-Execute](plan-and-execute.md)**: The canonical single-agent planning pattern. Long-horizon agents build on plan-and-execute with checkpointing and recovery.
- **[Tree-Search Agents](tree-search-agents.md)**: Search over reasoning paths. Combines with STaR for exploring multiple rationales per question.
- **[Self-Improving Agents](self-improving-agents.md)**: STaR is a form of self-improvement — the model trains on its own outputs. The same bootstrapping pattern applies to long-horizon agent optimization.
- **[Agent Failure Modes](agent-failure-modes.md)**: Long-horizon agents exhibit unique failure patterns — goal drift, compounding errors, exploration inefficiency. The failure taxonomy on that page applies.
- **[Deep Research Agents](deep-research-agents.md)**: The canonical long-horizon use case. Research agents search, read, synthesize, and iterate over hours of autonomous execution.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "What is the key difference between STaR and V-STaR?",
        "options": [
            "V-STaR uses a larger model than STaR",
            "V-STaR adds a verifier that scores rationale quality independently of answer correctness",
            "V-STaR trains on all rationales while STaR filters",
            "V-STaR requires human feedback while STaR is fully automated"
        ],
        "correct": 1,
        "explanation": "STaR filters rationales by answer correctness only. V-STaR trains a verifier model to score rationale quality, filtering out &#39;lucky&#39; rationales where the reasoning is wrong but the answer happens to be correct."
    },
    {
        "question": "Why do METR evaluations go beyond standard accuracy metrics for long-horizon agents?",
        "options": [
            "Standard metrics are too expensive to compute",
            "Long-horizon agents have unique failure modes like goal drift and compounding errors that don&#39;t appear in short benchmarks",
            "METR only cares about task completion time",
            "Long-horizon agents cannot be evaluated with accuracy metrics"
        ],
        "correct": 1,
        "explanation": "Standard short-horizon benchmarks test single-turn or few-turn responses. Long-horizon agents operating over 100-1000 steps exhibit failure modes like goal drift (agent slowly deviates from the original objective) and compounding errors (a small mistake early in the trajectory cascades) that short benchmarks cannot detect."
    },
    {
        "question": "In the STaR training loop, what happens when the model generates an incorrect answer?",
        "options": [
            "The rationale is discarded and the model is penalized",
            "The model receives a hint and retries; if still incorrect, the rationale is discarded",
            "The rationale is still added to the training set with a negative weight",
            "The model is reset to its previous checkpoint"
        ],
        "correct": 1,
        "explanation": "STaR provides a hint (e.g., &#39;Your previous attempt was incorrect. Try a different approach.&#39;) and lets the model retry. If the model still produces an incorrect answer after the hint, the rationale is discarded. This bootstrapping process gradually builds a set of correct reasoning traces."
    },
    {
        "question": "What is the recommended checkpoint frequency for a long-horizon agent?",
        "options": [
            "After every single action",
            "After every subgoal completion, not after every action",
            "Only at the very end of the task",
            "Every 10 tokens generated"
        ],
        "correct": 1,
        "explanation": "Checkpointing after every subgoal completion balances the trade-off: too frequent (every action) wastes tokens on state serialization; too rare risks losing large amounts of work on failure recovery. A subgoal is a meaningful unit of progress that justifies a checkpoint."
    },
    {
        "question": "What does METR&#39;s recovery rate metric measure?",
        "options": [
            "How quickly the model generates tokens after an error",
            "Success rate after an intermediate failure during a long-horizon task",
            "The percentage of API calls that succeed",
            "How many times the agent replans before succeeding"
        ],
        "correct": 1,
        "explanation": "Recovery rate measures whether the agent can self-correct after encountering a failure mid-trajectory, without human intervention. This is a critical capability for long-horizon agents — a model that succeeds only when everything goes perfectly is not useful for real-world autonomous operation."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="long-horizon-agents" data-cards='[
    {"front": "What is the core problem STaR solves?", "back": "The bootstrapping problem: you need reasoning traces to train reasoning, but the model can&#39;t reason initially. STaR generates rationales, filters by correctness, and fine-tunes on the good ones."},
    {"front": "How does V-STaR differ from STaR?", "back": "V-STaR adds a verifier model that scores rationale quality independently of answer correctness, filtering out lucky guesses. STaR filters only by whether the final answer is correct."},
    {"front": "What four metrics does METR evaluation use for long-horizon agents?", "back": "Task completion rate, efficiency (steps vs optimal), recovery rate (success after failure), and goal coherence (alignment with original objective over long trajectories)."},
    {"front": "How do you prevent goal drift in a long-horizon agent?", "back": "Periodic coherence checks every N steps comparing current trajectory to the original goal. Store the original goal in an immutable prompt section. Trigger replanning on drift detection."},
    {"front": "What is the credit assignment problem in long-horizon agents?", "back": "When a 500-step trajectory fails, identifying which step caused the failure. The error at step 50 may only manifest at step 450. Solutions include dense reward signals and trajectory replay."},
    {"front": "What three stages does a long-horizon agent use for failure recovery?", "back": "Detect (monitor identifies stalled progress), diagnose (determine if local retry or full replan needed), recover (backtrack to checkpoint and retry, or replan from current state)."}
]'></div>

