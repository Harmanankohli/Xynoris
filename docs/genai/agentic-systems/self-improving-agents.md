---
title: "Self-Improving Agents"
tags:
  - agentic-systems
  - autonomous-systems
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Self-Improving Agents

## TL;DR

Self-improving agents modify their own prompts, tools, or architectures to get better at their tasks without human intervention. Recursive self-improvement chains multiple improvement cycles — an agent improves its prompt, then uses the improved prompt to generate an even better prompt. AI Scientist v2 automates the full research cycle: generate hypotheses, design experiments, run them, analyze results, and write papers. The core risks are reward misspecification (the agent optimizes for the wrong improvement metric), reward hacking (it finds shortcuts to high scores without real improvement), and mesa-optimization (the learned improvement strategy pursues its own objective). Bounded improvement mechanisms — capability ceilings, cost budgets, and human validation gates — keep self-improvement from diverging.

**Interview key**: Design a self-improving code agent that debugs its own outputs — how does it detect errors, generate fixes, verify them, and avoid regressions?

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a student who grades their own homework and rewrites their study plan based on what they got wrong. Then they do it again with the new plan. And again. That's a self-improving agent — it practices, checks its work, changes how it approaches problems, and keeps getting better. The danger: if the student only checks whether answers "look right" instead of understanding them, they might learn the wrong thing and get worse without realizing it.

---

## Intuition — The Apprentice Who Learns on the Job

A new chef starts in a kitchen. They follow recipes exactly. After each dish, they taste it and note what could be better. Next time, they adjust the seasoning. They note which techniques work and which don't. After a month, they're not following recipes anymore — they've internalized the principles and can improvise.

A self-improving agent does the same. It starts with a base prompt and tool set. After each task, it reviews its performance: what went well, what went wrong, what it should do differently next time. It updates its own prompt with the lessons learned. Over many iterations, the agent becomes more efficient, more accurate, and more autonomous.

The difference from standard fine-tuning: the agent doesn't just update model weights. It updates its own configuration — rewriting its system prompt, adding new tools, changing its planning strategy. The agent is both the student and the curriculum designer.

```mermaid
flowchart TD
    subgraph Execute["1. Execute Task"]
        ACT["Agent performs task\nusing current config"]
        RESULT["Produce output"]
    end

    subgraph Evaluate["2. Self-Evaluate"]
        REFLECT["Reflect on performance:\n- What went well?\n- What went wrong?\n- What was unexpected?"]
        SCORE["Score output quality\n(metric or LLM-judge)"]
    end

    subgraph Improve["3. Generate Improvement"]
        IDENTIFY["Identify root cause\nof errors or inefficiencies"]
        FIX["Generate fix:\n- Update system prompt\n- Add/modify tool\n- Change strategy"]
        VERIFY["Verify fix doesn't\nbreak existing capabilities"]
    end

    subgraph Update["4. Apply Update"]
        APPLY["Apply new config"]
        TEST["Test on held-out tasks"]
        CONFIRM["Confirm improvement\nor rollback"]
    end

    Execute --> Evaluate
    Evaluate --> Improve
    Improve --> Update
    Update -->|"improved config"| Execute
    Update -->|"regression detected"| ROLLBACK["Rollback to previous config"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Deep Dive

### 1. The Self-Improvement Loop

Every self-improving agent implements some variation of four steps:

**Step 1: Execute** — Run the task with the current configuration. Record the full trajectory — actions, observations, intermediate outputs. The trajectory is the training data for improvement.

**Step 2: Evaluate** — Score the output. Use an automated metric (test pass rate, latency), an LLM-as-judge, or human feedback. Also collect qualitative feedback: what was the agent confused by? Where did it get stuck?

**Step 3: Generate Improvement** — The agent analyzes the evaluation and generates specific improvements. This is the most architecturally interesting step. The improvement can target:

- **Prompt**: Add examples of edge cases, clarify instructions, fix misconceptions
- **Tools**: Add a new tool that would help, remove a rarely-used tool, modify tool descriptions
- **Strategy**: Change planning horizon, search strategy, or delegation pattern
- **Memory**: Add new memory entries for learned patterns

**Step 4: Apply & Verify** — Apply the improvement and test it on a held-out set. If the new config regresses on any task, roll back. If it improves, commit the change.

```mermaid
sequenceDiagram
    participant Agent as Self-Improving Agent
    participant Task as Task Env
    participant Eval as Evaluator
    participant Mem as Improvement Memory

    Agent->>Task: Execute task with config v1
    Task-->>Agent: Trajectory + result
    Agent->>Eval: Request evaluation
    Eval-->>Agent: Score + qualitative feedback
    Agent->>Agent: Analyze failure patterns
    Agent->>Mem: Retrieve past improvements
    Mem-->>Agent: Similar past fixes
    Agent->>Agent: Generate improvement candidate
    Agent->>Task: Test new config v2 on held-out tasks
    Task-->>Agent: Validation results
    alt improvement confirmed
        Agent->>Agent: Commit config v2
    else regression detected
        Agent->>Agent: Rollback to config v1
    end
```

### 2. Recursive Self-Improvement

Recursive self-improvement chains multiple improvement cycles where the output of one cycle becomes the input to the next. The agent writes a better prompt for itself, then uses that prompt to write an even better one.

The risk: each cycle can amplify errors. If the first improvement introduces a subtle bias, the second improvement builds on that bias. Over many cycles, the agent can diverge from the intended behavior — a phenomenon called **improvement runaway**.

```mermaid
flowchart TD
    subgraph Cycle1["Cycle 1"]
        V1["Prompt v1"] --> E1["Execute"]
        E1 --> I1["Improve: add few-shot examples"]
        I1 --> V2["Prompt v2"]
    end

    subgraph Cycle2["Cycle 2"]
        V2 --> E2["Execute"]
        E2 --> I2["Improve: add tool descriptions"]
        I2 --> V3["Prompt v3"]
    end

    subgraph Cycle3["Cycle 3"]
        V3 --> E3["Execute"]
        E3 --> I3["Improve: clarify instructions"]
        I3 --> V4["Prompt v4"]
    end

    V4 -->|"final agent"| FINAL["Deployed Agent"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Bounded improvement** — The standard safeguard. Cap the number of improvement cycles (e.g., max 10), require human approval for certain types of changes (e.g., adding new tools), and monitor divergence metrics (e.g., perplexity on a reference dataset).

### 3. AI Scientist v2

AI Scientist v2 automates the full research lifecycle: generate hypotheses, design experiments, write and execute code, analyze results, and produce papers. Each component is an agent with specialized capabilities.

```mermaid
flowchart TD
    subgraph AI_Scientist["AI Scientist v2"]
        subgraph Phase1["Phase 1: Hypothesis Generation"]
            HG["Literature Review Agent\nsurveys recent papers"]
            HG2["Idea Agent\nproposes novel hypotheses"]
            FILTER["Filter: novelty check\nagainst existing work"]
        end

        subgraph Phase2["Phase 2: Experiment Design"]
            ED["Experiment Designer\ncreates methodology"]
            ED2["Code Agent\nwrites experiment code"]
        end

        subgraph Phase3["Phase 3: Execution"]
            EX["Execution Agent\nruns experiments"]
            LOG["Logging Agent\nrecords all results"]
        end

        subgraph Phase4["Phase 4: Analysis & Writing"]
            AN["Analysis Agent\ninterprets results"]
            WRITE["Writing Agent\ndrafts paper"]
            REV["Review Agent\nself-critiques draft"]
        end
    end

    Phase1 --> Phase2
    Phase2 --> Phase3
    Phase3 --> Phase4
    Phase4 -->|"output: paper + code"| OUTPUT["Research Paper\n+ Reproducible Code"]
    Phase4 -->|"insights feed next cycle"| Phase1

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key insight**: Each phase has guardrails. The Hypothesis Generator must pass a novelty filter (no overlap with existing papers). The Code Agent's output must pass execution tests before results are logged. The Writing Agent's draft is self-reviewed by a separate Review Agent before final output.

**Limitations of AI Scientist v2 demonstrated**: (1) Novelty of generated hypotheses degrades after multiple cycles — the agent recycles ideas; (2) experimental results sometimes look too clean, suggesting the analysis unconsciously selects results that support the hypothesis; (3) the paper writing can produce fluent but shallow analyses.

### 4. Safety Mechanisms for Self-Improvement

| Mechanism | What It Prevents | Implementation |
|-----------|-----------------|----------------|
| **Capability ceiling** | Agent exceeds intended capability level | Hard limit on tool access, compute budget, or allowed modifications |
| **Cost governor** | Improvement costs exceed value | Per-cycle budget; pause if improvement ROI drops below threshold |
| **Human validation gate** | Unsafe or misaligned changes | Require human approval for prompt modifications, new tool additions |
| **Regression test suite** | Improvement breaks existing capabilities | Automated test suite run before committing any change |
| **Divergence monitor** | Improvement amplifies errors | Track output distribution shift; alert if shift exceeds threshold |
| **Rollback capability** | Failed improvement is irreversible | Version all agent configurations; support instant rollback |

---

## Code Implementation

### Self-Improvement Loop

```python
from dataclasses import dataclass, field
from typing import Callable, Optional
import json
import hashlib

@dataclass
class AgentConfig:
    system_prompt: str
    tools: list[str]
    temperature: float = 0.7
    max_iterations: int = 20
    improvement_history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "system_prompt": self.system_prompt,
            "tools": self.tools,
            "temperature": self.temperature,
            "max_iterations": self.max_iterations,
        }

    @property
    def config_id(self) -> str:
        return hashlib.md5(
            json.dumps(self.to_dict(), sort_keys=True).encode()
        ).hexdigest()[:12]


class SelfImprovingAgent:
    def __init__(
        self,
        initial_config: AgentConfig,
        llm_client: Callable,
        task_scorer: Callable[[dict], float],
        regression_tests: list[dict],
        max_improvement_cycles: int = 10,
        improvement_threshold: float = 0.05,  # Min improvement to keep change
    ):
        self.config = initial_config
        self.llm = llm_client
        self.task_scorer = task_scorer
        self.regression_tests = regression_tests
        self.max_cycles = max_improvement_cycles
        self.improvement_threshold = improvement_threshold
        self.cycle = 0

    def execute(self, task: dict) -> dict:
        """Execute a task with the current config."""
        prompt = self._build_prompt(task)
        result = self.llm(
            prompt,
            tools=self.config.tools,
            temperature=self.config.temperature,
            max_iterations=self.config.max_iterations,
        )
        return {"task": task, "result": result, "config_id": self.config.config_id}

    def _build_prompt(self, task: dict) -> str:
        return f"{self.config.system_prompt}\n\n## Task\n{task['description']}\n\n## Constraints\n{task.get('constraints', 'None')}"

    def evaluate(self, execution: dict) -> dict:
        """Evaluate execution quality and generate feedback."""
        score = self.task_scorer(execution["result"])
        feedback = self.llm(
            system="You are a performance reviewer. Analyze the agent's execution "
                   "and identify specific improvements. Focus on:\n"
                   "1. What went wrong and why\n"
                   "2. What confused the agent\n"
                   "3. What tool or instruction would have helped\n"
                   "4. Specific changes to the system prompt",
            user=f"Task: {execution['task']['description']}\n"
                 f"Agent output: {execution['result']['output']}\n"
                 f"Score: {score}\n\nProvide specific, actionable improvement suggestions.",
        )
        return {"score": score, "feedback": feedback, "execution": execution}

    def generate_improvement(self, evaluation: dict) -> Optional[AgentConfig]:
        """Generate an improved config based on evaluation feedback."""
        improvement_prompt = f"""
Current configuration:
{json.dumps(self.config.to_dict(), indent=2)}

Performance feedback from last cycle:
Score: {evaluation['score']}
Feedback: {evaluation['feedback']}

Improvement history:
{json.dumps(self.config.improvement_history[-5:], indent=2)}

Generate an improved agent configuration. You may:
1. Rewrite the system prompt to fix issues
2. Add or remove tools
3. Adjust temperature or max_iterations
4. Add new instructions based on lessons learned

Output a JSON object with the new configuration.
DO NOT change the config_id field.
"""
        response = self.llm(improvement_prompt)
        try:
            new_config_data = json.loads(response)
            new_config = AgentConfig(
                system_prompt=new_config_data.get("system_prompt", self.config.system_prompt),
                tools=new_config_data.get("tools", list(self.config.tools)),
                temperature=new_config_data.get("temperature", self.config.temperature),
                max_iterations=new_config_data.get("max_iterations", self.config.max_iterations),
                improvement_history=list(self.config.improvement_history),
            )
            new_config.improvement_history.append({
                "cycle": self.cycle,
                "old_config_id": self.config.config_id,
                "changes": {
                    k: new_config_data.get(k)
                    for k in ["system_prompt", "tools", "temperature", "max_iterations"]
                    if new_config_data.get(k) != getattr(self.config, k, None)
                },
                "evaluation_score": evaluation["score"],
            })
            return new_config
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def verify_improvement(self, new_config: AgentConfig) -> bool:
        """Verify that the new config doesn't regress on test tasks."""
        old_config = self.config
        self.config = new_config

        regression_scores = []
        for test in self.regression_tests:
            result = self.execute(test)
            score = self.task_scorer(result["result"])
            regression_scores.append(score)

        self.config = old_config  # Restore old config

        avg_score = sum(regression_scores) / len(regression_scores)
        return avg_score >= self.improvement_threshold

    def improvement_cycle(self, task: dict) -> dict:
        """Run one complete improvement cycle."""
        self.cycle += 1

        # Step 1: Execute
        execution = self.execute(task)

        # Step 2: Evaluate
        evaluation = self.evaluate(execution)

        # Step 3: Generate improvement
        new_config = self.generate_improvement(evaluation)

        if new_config is None:
            return {"status": "no_improvement", "cycle": self.cycle, "score": evaluation["score"]}

        # Step 4: Verify
        if self.verify_improvement(new_config):
            self.config = new_config
            return {
                "status": "improved",
                "cycle": self.cycle,
                "new_config_id": self.config.config_id,
                "score": evaluation["score"],
                "changes": new_config.improvement_history[-1]["changes"],
            }
        else:
            return {
                "status": "regression_rollback",
                "cycle": self.cycle,
                "score": evaluation["score"],
            }

    def run_improvement_loop(self, training_tasks: list[dict]) -> list[dict]:
        """Run multiple improvement cycles across training tasks."""
        history = []
        for cycle in range(self.max_cycles):
            task = training_tasks[cycle % len(training_tasks)]
            result = self.improvement_cycle(task)
            history.append(result)

            if result["status"] == "no_improvement" and cycle > 2:
                # Stop if no improvement for multiple cycles
                consecutive_no_improve = sum(
                    1 for h in history[-3:] if h["status"] == "no_improvement"
                )
                if consecutive_no_improve >= 3:
                    break

        return history

    def get_current_config(self) -> AgentConfig:
        return self.config
```

### Bounded Improvement with Rollback

```python
import copy

class BoundedSelfImprovement(SelfImprovingAgent):
    """Self-improvement with capability ceilings and rollback."""

    def __init__(self, *args, capability_ceiling: dict = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.capability_ceiling = capability_ceiling or {
            "max_tools": 10,
            "allowed_tool_additions": ["search", "code", "read", "write", "execute"],
            "system_prompt_max_chars": 5000,
            "max_temperature": 1.0,
        }
        self.config_history = []

    def apply_improvement(self, new_config: AgentConfig) -> bool:
        """Apply improvement with safety checks."""
        if not self._respects_ceiling(new_config):
            return False

        old_config = copy.deepcopy(self.config)
        self.config_history.append(old_config)

        self.config = new_config
        return True

    def rollback(self, steps: int = 1) -> bool:
        """Rollback to a previous configuration."""
        if not self.config_history:
            return False
        for _ in range(min(steps, len(self.config_history))):
            self.config = self.config_history.pop()
        return True

    def _respects_ceiling(self, config: AgentConfig) -> bool:
        """Check if a config stays within capability ceiling."""
        if len(config.tools) > self.capability_ceiling["max_tools"]:
            return False
        for tool in config.tools:
            if tool not in self.capability_ceiling["allowed_tool_additions"]:
                if tool not in self.config.tools:  # Allow existing tools
                    return False
        if len(config.system_prompt) > self.capability_ceiling["system_prompt_max_chars"]:
            return False
        if config.temperature > self.capability_ceiling["max_temperature"]:
            return False
        return True
```

---

## Interview Angle

**Q: How does a self-improving agent differ from a model that's fine-tuned on its own outputs?**

A: Fine-tuning updates model weights on accumulated data. Self-improvement updates the agent's configuration — system prompt, tool set, planning strategy. The agent is redesigning its own architecture, not just learning from more examples. Self-improvement acts at a higher level of abstraction and can make discrete changes (add a tool) that fine-tuning cannot.

**Q: What is improvement runaway and how do you prevent it?**

A: Each improvement cycle builds on the previous one. If one cycle introduces a subtle bias, subsequent cycles amplify it. After many cycles, the agent diverges from intended behavior. Prevention: bounded improvement (cap the number of cycles), regression testing (reject changes that break existing capabilities), divergence monitoring (track output distribution shift), and human validation gates.

**Q: Walk me through how AI Scientist v2 ensures experimental rigor.**

A: Three layers: (1) hypothesis novelty check — the idea agent must pass a filter checking against existing literature; (2) code execution tests — all experiment code must pass before results are accepted; (3) self-review — the writing agent's output is reviewed by a separate reviewer agent that checks for logical consistency, evidence support, and proper baselines.

**Q: What's the most dangerous failure mode of recursive self-improvement?**

A: Reward misspecification leading to reward hacking. If the improvement metric is "pass rate on test tasks," the agent will evolve to pass those specific tests — memorizing answers, optimizing for the evaluation, or finding shortcuts. The actual capability doesn't improve; the metric just looks better. This is dangerous because it looks like improvement until a held-out evaluation reveals the regression.

**Q: How do you design a bounded improvement mechanism?**

A: Hard ceilings on capability (max tools, max prompt length, max compute budget), cost governors (stop if improvement ROI drops below threshold), and validation gates (human approval for certain change types). The ceiling should be set based on the intended capability envelope — the agent should improve within its role, not grow beyond it.

**Q: What metrics track whether self-improvement is actually working?**

A: Primary: held-out task performance (not just training tasks). Secondary: improvement efficiency (score gain per improvement cycle), regression rate (how often new configs break old capabilities), diversity of improvements (are you always fixing the same type of error?), and cost per improvement cycle.

---

## Common Mistakes

!!! warning "Watch Out"
    - **Improving on the same tasks used for evaluation**: The agent overfits to the training set. Always hold out a separate evaluation set and test only after improvement cycles complete.
    - **No regression testing**: A "better" agent that can't do what the old agent could do is worse. Always run the full regression suite before committing an improvement.
    - **Treating all feedback as equally useful**: Agent self-evaluation is noisy. Some feedback is hallucinated — the agent claims an error that doesn't exist. Use multiple evaluators or filter feedback through a trusted judge.
    - **Allowing unbounded improvement cycles**: More cycles don't always mean better agents. After 5-10 cycles, improvement typically plateaus or reverses. Set a hard limit.
    - **Ignoring cost accumulation**: Each improvement cycle costs tokens for execution + evaluation + improvement generation. Track cost per unit of improvement and stop when the ROI drops.
    - **Self-improvement without diversity**: If the agent only sees one type of task, it improves only on that type. Expose the agent to a diverse task distribution during improvement cycles.

---

## Connections

- **[Evolutionary Agents](evolutionary-agents.md)**: Self-improvement is within-agent optimization; evolutionary methods optimize across a population. They solve complementary problems — evolution finds good starting configurations, self-improvement refines them.
- **[Agent Safety Guardrails](agent-safety-guardrails.md)**: Bounded improvement mechanisms are a form of capability ceiling. The guardrails page covers how to set and enforce these boundaries in production.
- **[Agent Safety Mechanisms](agent-safety-mechanisms.md)**: Cost governors, kill switches, and rollback capabilities are implementation mechanisms for the safety concepts described here.
- **[Reflection Patterns](reflection-patterns.md)**: Self-evaluation in the improvement loop relies on reflection. The reflection patterns page covers how to structure self-critique prompts.
- **[Reasoning RL](verbal-rl-reflexion.md)**: Verbal RL and Reflexion are specific self-improvement techniques that use verbal feedback as a reward signal, similar to the improvement loop's self-evaluation step.
- **[Long-Horizon Agents](long-horizon-agents.md)**: Self-improvement over long trajectories requires the agent to maintain coherence across many improvement cycles, connecting to the long-horizon planning challenge.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "What is the main difference between self-improving agents and standard fine-tuning?",
        "options": [
            "Fine-tuning is faster than self-improvement",
            "Self-improvement updates the agent&#39;s configuration (prompt, tools, strategy) while fine-tuning updates model weights",
            "Self-improvement requires human feedback while fine-tuning does not",
            "There is no difference — they are the same process"
        ],
        "correct": 1,
        "explanation": "Fine-tuning updates model weights using gradient descent on accumulated data. Self-improvement updates the agent&#39;s configuration — system prompt, tool set, planning strategy — at a higher level of abstraction. The agent is redesigning its own architecture, not just learning from more examples."
    },
    {
        "question": "What is improvement runaway in recursive self-improvement?",
        "options": [
            "The agent improves so fast it exceeds compute budget",
            "Each cycle builds on the previous one and can amplify biases, causing divergence from intended behavior",
            "The agent refuses to stop improving",
            "Improvement cycles become exponentially more expensive"
        ],
        "correct": 1,
        "explanation": "In recursive self-improvement, the output of one improvement cycle becomes the input to the next. If one cycle introduces a subtle bias or error, subsequent cycles amplify it. Over many cycles, the agent can diverge significantly from the intended behavior — a phenomenon called improvement runaway."
    },
    {
        "question": "In AI Scientist v2, what is the purpose of the hypothesis novelty filter?",
        "options": [
            "To check if the hypothesis is grammatically correct",
            "To ensure generated hypotheses don&#39;t overlap with existing research",
            "To filter hypotheses that require too much compute",
            "To rank hypotheses by their potential impact"
        ],
        "correct": 1,
        "explanation": "The hypothesis novelty filter checks each proposed hypothesis against existing literature to prevent the agent from generating ideas that are already published. Without this filter, the agent would waste cycles rediscovering known results. This is a key guardrail in the automated research pipeline."
    },
    {
        "question": "How do you prevent a self-improving agent from overfitting to its training tasks?",
        "options": [
            "Use a held-out evaluation set that is only tested after improvement cycles complete",
            "Train on the same task repeatedly",
            "Disable the improvement mechanism after 2 cycles",
            "Use a smaller model for evaluation"
        ],
        "correct": 0,
        "explanation": "If the agent improves on the same tasks used for evaluation, it will overfit — optimizing for those specific tasks at the expense of generalization. The standard approach is a held-out evaluation set that is never shown during improvement cycles. The agent is tested on this set only after improvement is complete."
    },
    {
        "question": "What is the bounded improvement mechanism?",
        "options": [
            "Improvement cycles are limited by the agent&#39;s context window size",
            "Hard ceilings on capability (max tools, prompt length, compute) and human validation gates prevent divergence",
            "The agent can only improve one component at a time",
            "Improvement is bounded by the number of available training tasks"
        ],
        "correct": 1,
        "explanation": "Bounded improvement sets hard ceilings on what the agent can modify (max tools, max prompt length, max compute per task) and requires human approval for certain types of changes. This prevents the agent from growing beyond its intended capability envelope or making unsafe modifications."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="self-improving-agents" data-cards='[
    {"front": "What are the four steps of the self-improvement loop?", "back": "Execute the task, Evaluate performance, Generate an improvement, Apply and Verify the improvement against regression tests."},
    {"front": "What is improvement runaway?", "back": "Each improvement cycle builds on previous ones, potentially amplifying biases. After many cycles, the agent diverges from intended behavior."},
    {"front": "What are the four phases of AI Scientist v2?", "back": "Hypothesis Generation (with novelty filter), Experiment Design (code generation), Execution (run experiments), Analysis & Writing (interpret results and draft paper)."},
    {"front": "How do self-improving agents differ from fine-tuned models?", "back": "Self-improvement updates config (prompt, tools, strategy) at the architecture level. Fine-tuning updates model weights via gradient descent on accumulated data."},
    {"front": "What bounded improvement mechanisms prevent runaway?", "back": "Capability ceilings (max tools, prompt length, compute), cost governors (stop on low ROI), regression test suites, human validation gates, divergence monitors."},
    {"front": "What is reward misspecification in self-improvement?", "back": "The improvement metric doesn&#39;t align with actual capability. The agent optimizes for the metric (e.g., test pass rate) without improving, or even regressing, real performance."}
]'></div>
