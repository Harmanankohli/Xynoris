---
title: "Self-Refine Agents"
tags:
  - agentic-systems
  - reasoning
  - iterative-refinement
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Self-Refine Agents

## TL;DR

Self-refine is the simplest self-improvement pattern: generate an output, give it feedback using the same model, generate an improved version, repeat. The Self-Refine paper (Madaan et al., 2023) showed this works for code, writing, and math — the model catches its own mistakes roughly 30% of the time on the first refinement pass. CRITIC extends this by grounding feedback in external tools — test execution, web search, or API validation — rather than relying on the model's internal knowledge. The core trade-off: ungrounded self-refine is cheap but limited (the model can't fix what it doesn't know is wrong), while tool-grounded refinement catches more errors but costs more per iteration. Two passes are usually enough; diminishing returns set in quickly after that.

**Interview key**: Explain the self-refine loop, distinguish grounded vs. ungrounded refinement, and discuss the self-correction paradox.

???+ eli5 "🧸 Explain Like I'm 5"
    You draw a picture, then you look at it and think, "Hmm, the eyes are too small." So you fix the eyes. Then you look again and think, "The nose is crooked," so you fix the nose. Then you look a third time and think, "Actually it looks fine." That's self-refine — you keep improving your own work by looking at it again and again. The trick is that sometimes you don't notice the mistakes, so you need a friend to point them out (that's the CRITIC approach — using tools as the friend).

---

## Intuition — The Rewriting Analogy

Think of writing an email. You draft it, then re-read it before hitting send. On the first re-read, you catch typos. On the second, you rephrase an awkward sentence. On the third, you notice you're being too harsh and soften the tone. After 2–3 passes, you stop finding issues and send it.

Self-refine is the same process, automated. The LLM generates output, then acts as its own editor. Each pass may improve quality — or it may make things worse (the "overthinking" problem, where you edit a perfectly fine sentence into something worse).

```mermaid
flowchart TD
    G[Generate Initial Output] --> FB[Generate Feedback]
    FB --> R{Stop refining?}
    R -->|"No, issues found"| I[Improve output]
    I --> FB
    R -->|"Yes, output is good"| F[Final Output]
    R -->|"Max iterations reached"| F

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. The Self-Refine Loop

Three steps, repeated:

1. **Generate**: LLM produces initial output given the task.
2. **Feedback**: Same LLM evaluates the output against criteria: "What's wrong with this? Be specific."
3. **Refine**: LLM produces an improved version incorporating the feedback.

The loop terminates when the feedback is empty (no issues found), a quality threshold is met, or max iterations is reached.

```python
def self_refine(task, llm, max_iterations=3):
    output = llm.generate(task)
    for i in range(max_iterations):
        feedback = llm.evaluate(output, task)
        if not feedback or feedback.is_empty():
            break
        output = llm.improve(output, feedback)
    return output
```

### 2. Self-Refine vs. Critique-Revise

Self-refine uses the **same model** for generation, feedback, and improvement — the entire loop lives in one context window. Critique-revise uses **separate agents** for the critic and generator roles, which prevents the model from rubber-stamping its own work.

| Aspect | Self-Refine | Critique-Revise |
|---|---|---|
| Generator | Same model | Separate agent |
| Critic | Same model, same context | Separate agent, separate prompt |
| Cost per iteration | 1 LLM call (feedback + refine in sequence) | 2 LLM calls (critic + generator) |
| Blind spots | High — same model has same gaps | Lower — fresh perspective |
| Best for | Creative writing, low-stakes polish | Code review, factual verification |

### 3. CRITIC — Tool-Grounded Self-Refinement

CRITIC (Gou et al., 2024) replaces the model's internal self-feedback with external tool validation. Instead of asking "Is this code correct?", CRITIC runs the code and feeds compiler errors back as feedback. Instead of asking "Does this fact check out?", it searches the web.

```mermaid
flowchart TD
    G[Generate Output] --> T{External Tool<br/>Validation}
    T -->|Pass| F[Final Output]
    T -->|Fail with errors| FB[Structured Feedback<br/>from tool]
    FB --> I[Improve Output]
    I --> T

linkStyle default stroke:#888,stroke-width:1.5px;
```

The feedback is no longer "the model thinks something might be wrong" — it's "the Python interpreter said `TypeError: 'int' object is not iterable`". This grounds refinement in objective reality.

**Supported tools in CRITIC:**

- **Code execution**: Run code → capture stdout/stderr → feed errors as feedback
- **Web search**: Query the web → fact-check claims → refine hallucinated facts
- **Calculator**: Verify numeric computations → flag arithmetic errors
- **API validation**: Call the API with generated parameters → catch schema violations

---

## Key Equations

### Refinement Improvement Rate

The expected improvement after $n$ self-refine iterations given grounded feedback:

$$Q_n = Q_0 + \sum_{i=1}^{n} \Delta_i \cdot (1 - \text{overcorrection}_i)$$

<!-- eli5-skip: explained in prose above -->

where $Q_0$ is initial quality, $\Delta_i$ is the improvement from iteration $i$, and overcorrection is the probability the refinement makes things worse.

| Symbol | Meaning |
|---|---|
| $Q_n$ | Quality after $n$ refinements |
| $Q_0$ | Initial output quality |
| $\Delta_i$ | Quality gain from iteration $i$ |
| $\text{overcorrection}_i$ | Probability iteration $i$ harms quality |

**Mini-example:** Initial quality 0.6. First refinement: Δ=0.2, overcorrection=0.05 → Q₁=0.79. Second refinement: Δ=0.1, overcorrection=0.15 → Q₂=0.875. Third refinement: Δ=0.02, overcorrection=0.3 → Q₃=0.889. Diminishing returns and rising overcorrection make iteration 3 barely worthwhile.

???+ eli5 "🧸 Explain Like I'm 5"
    The first time you check your homework, you catch the biggest mistakes. The second time, you catch smaller ones. The third time, you start second-guessing answers that were right. Each fix helps less and you might even break things that were fine. That's why checking twice is usually enough.

### Grounding Benefit Ratio

The ratio of improvement from grounded vs. ungrounded self-refinement:

$$G = \frac{R_{\text{grounded}} - R_{\text{base}}}{R_{\text{ungrounded}} - R_{\text{base}}}$$

<!-- eli5-skip: explained in prose above -->

Empirically, $G \approx 2\text{--}5$: grounded refinement is 2–5x more effective per iteration than ungrounded.

| Symbol | Meaning |
|---|---|
| $R_{\text{grounded}}$ | Task success rate with tool-grounded refinement |
| $R_{\text{ungrounded}}$ | Task success rate with self-feedback |
| $R_{\text{base}}$ | Baseline success rate without refinement |

**Mini-example:** Code generation: base rate 40%, ungrounded self-refine 48% (G=1.4x), grounded self-refine with test execution 75% (G=5.8x). Grounded triples the improvement.

???+ eli5 "🧸 Explain Like I'm 5"
    If you check your math homework by just looking at it again, you catch a few mistakes. But if you check it by typing every answer into a calculator, you catch almost all mistakes. The calculator is "grounding" — it shows you what's really right or wrong, not just what you think might be wrong.

---

## Code Implementation

### Self-Refine Agent with Iterative Feedback

```python
from openai import OpenAI

client = OpenAI()

class SelfRefineAgent:
    def __init__(self, model="gpt-4o", max_iterations=3):
        self.model = model
        self.max_iterations = max_iterations

    def generate(self, task: str) -> str:
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": task}],
        )
        return resp.choices[0].message.content

    def get_feedback(self, task: str, output: str) -> str:
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": (
                    f"Task: {task}\n\nCurrent output:\n{output}\n\n"
                    "Provide specific, actionable feedback to improve this output. "
                    "Identify at least 3 issues. If the output is already excellent, say 'ACCEPT'."
                ),
            }],
        )
        return resp.choices[0].message.content

    def refine(self, task: str, output: str, feedback: str) -> str:
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": (
                    f"Task: {task}\n\nPrevious output:\n{output}\n\n"
                    f"Feedback to address:\n{feedback}\n\n"
                    "Generate an improved version."
                ),
            }],
        )
        return resp.choices[0].message.content

    def run(self, task: str) -> str:
        output = self.generate(task)

        for i in range(self.max_iterations):
            feedback = self.get_feedback(task, output)

            if "ACCEPT" in feedback.upper() and len(feedback) < 50:
                break

            output = self.refine(task, output, feedback)

        return output

agent = SelfRefineAgent()
result = agent.run("Write a haiku about machine learning")
print(result)
```

### CRITIC — Tool-Grounded Refinement

```python
import subprocess
import tempfile
from openai import OpenAI

client = OpenAI()

class CRITICAgent:
    def __init__(self, model="gpt-4o"):
        self.model = model

    def _execute_code(self, code: str) -> str:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        ) as f:
            f.write(code)
            f.flush()
            result = subprocess.run(
                ["python3", f.name],
                capture_output=True, text=True, timeout=10
            )
            return result.stdout + result.stderr

    def generate_code(self, task: str) -> str:
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": f"Write Python code for: {task}. Return only the code."
            }],
        )
        return resp.choices[0].message.content

    def refine_with_tool(self, task: str, code: str) -> str:
        execution_result = self._execute_code(code)

        resp = client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": (
                    f"Task: {task}\n\nPrevious code:\n{code}\n\n"
                    f"Execution result:\n{execution_result}\n\n"
                    "Fix the code based on the execution output. "
                    "Return only the fixed code."
                ),
            }],
        )
        return resp.choices[0].message.content

    def run(self, task: str, max_iterations: int = 3) -> str:
        code = self.generate_code(task)

        for i in range(max_iterations):
            execution_result = self._execute_code(code)

            if "Error" not in execution_result and "Traceback" not in execution_result:
                break

            code = self.refine_with_tool(task, code)

        return code

agent = CRITICAgent()
result = agent.run("Write a function that finds all prime numbers up to n using the Sieve of Eratosthenes")
print(result)
```

---

## Interview Angle

Interviewers ask about self-refine to evaluate your understanding of iterative improvement and when it's worth the extra cost.

!!! info "What Interviewers Want to Hear"
    - **Self-refine is not always beneficial**: Overcorrection and hallucination of errors make it risky for factual tasks.
    - **Grounding is the key lever**: CRITIC-style tool integration turns self-refine from guessing into measurement.
    - **Cost-quality Pareto frontier**: 2 iterations is the sweet spot — more runs into diminishing returns.

**Common question phrasings:**

1. "Design an agent that self-corrects its code without human feedback. What mechanisms do you use?"
2. "What is the self-correction paradox and how do you mitigate it?"
3. "Compare self-refine to the critique-revise pattern. When would you use each?"
4. "Your self-refine agent keeps making outputs worse after iteration 3. Diagnose the problem."
5. "How would you ground self-refinement for a factual question answering agent?"
6. "Walk me through the CRITIC architecture and how it differs from standard self-refine."
7. "Design an evaluation framework to determine whether self-refine is improving your agent."
8. "What feedback granularity works best for self-refinement — scores, binary pass/fail, or structured critiques?"

## Common Mistakes

- **Infinite loops**: The agent keeps finding minor issues to fix. Set max iterations (2–3) hard limit regardless of feedback.
- **Ungrounded refinement for factual tasks**: The model hallucinates errors in its own correct output and "fixes" them into wrong answers. Ground in tools or skip refinement entirely for factual recall.
- **Same context window for all iterations**: The model's self-critique gets lost in accumulated context. Reset or trim the context between iterations.
- **No structured feedback format**: "This could be better" is useless feedback. Require structured output: specific issue + location + suggested fix.
- **Treating all outputs equally**: Apply self-refine selectively based on confidence. High-confidence outputs (where the model is sure) benefit less from refinement than low-confidence ones.

## Connections

- **Prerequisite:** [Agent Architectures](agent-architectures.md) — Self-refine is the simplest form of the Deep Agent's self-correction loop.
- **Related:** [Reflection Patterns](reflection-patterns.md) — Self-refine is the most basic reflection pattern. Critique-revise and Evaluator-Optimizer are more structured alternatives.
- **Related:** [Verbal RL & Reflexion](verbal-rl-reflexion.md) — Reflexion extends self-refine with persistent memory of past mistakes across tasks.
- **Next:** [Tree Search Agents](tree-search-agents.md) — Instead of iterative refinement on one path, explore multiple paths in parallel.
- **Paper:** [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651) — Madaan et al., 2023.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the self-correction paradox?", "options": ["Self-refinement costs too much to be practical", "LLMs often make their answers worse when asked to self-correct without external grounding, because they hallucinate errors in correct output", "Self-refinement always improves output", "The paradox is that self-refinement works for humans but not for LLMs"], "correct": 1, "explanation": "Multiple studies show that ungrounded self-reflection degrades performance on factual and reasoning tasks. The model introduces new errors or &#39;corrects&#39; things that were already right. The fix is to ground reflection in external signals — test execution, retrieval, or human feedback — rather than asking the model to self-correct from memory alone."}, {"question": "What distinguishes CRITIC from standard self-refine?", "options": ["CRITIC uses a larger model for generation", "CRITIC replaces the model&#39;s internal self-feedback with external tool validation (code execution, web search, etc.)", "CRITIC runs fewer iterations by default", "CRITIC only works for code generation tasks"], "correct": 1, "explanation": "CRITIC grounds refinement in objective tool output. Instead of asking &#39;Is this correct?&#39;, it runs the code and feeds compiler errors back, or searches the web and fact-checks claims. This grounded feedback is 2-5x more effective per iteration than ungrounded self-feedback."}, {"question": "How many self-refine iterations are typically optimal?", "options": ["Exactly 1", "2-3 iterations — diminishing returns and rising overcorrection risk make more iterations counterproductive", "Until the model returns &#39;ACCEPT&#39;", "10+ iterations to ensure maximum quality"], "correct": 1, "explanation": "Empirical results show that 2-3 iterations form the Pareto frontier. The first pass catches the biggest issues (+20-30% improvement). The second catches smaller issues (+5-10%). By the third pass, overcorrection risk (3-30%) often exceeds the marginal gain."}, {"question": "When is ungrounded self-refine most likely to harm output quality?", "options": ["When the model has strong knowledge of the domain", "When the task is factual recall — the model may hallucinate errors in correct facts and &#39;fix&#39; them into wrong answers", "When the output is very long", "When using a small model"], "correct": 1, "explanation": "Ungrounded self-refine is most dangerous for factual recall. The model doesn&#39;t know that its answer is correct, so it invents problems and &#39;corrects&#39; them, turning right answers into wrong ones. For creative writing or brainstorming, the risk is lower because there&#39;s no single correct answer to break."}, {"question": "What feedback format produces the best refinement results?", "options": ["A single score from 0-100", "Structured feedback with specific issue, location in the output, and suggested fix", "\"Good\" or \"Bad\" binary feedback", "No feedback — just regenerate"], "correct": 1, "explanation": "Structured feedback produces the best results because it tells the model exactly what to change and where. A score doesn&#39;t explain what&#39;s wrong. Vague feedback (&#39;this could be better&#39;) doesn&#39;t guide the model. Specific issue + location + suggested fix gives the model an actionable improvement plan."}]'></div>

