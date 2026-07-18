---
title: Reflection & Self-Critique Patterns
tags:
  - genai
  - agentic-systems
  - reflection-patterns
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Reflection & Self-Critique Patterns

## TL;DR

Agents that never check their own work make mistakes they could have caught. Reflection patterns give the agent a second pass — generate output, evaluate it against criteria, and revise before finalizing. The critical design choice is whether the evaluator is the same model reflecting on its own output (simple reflection) or a separate agent with its own rubric (Evaluator-Optimizer). Self-reflection is cheap but prone to rubber-stamping; a separate critic catches more errors but costs more. Use reflection when quality matters more than speed, and skip it when the model lacks the knowledge to self-correct — the self-correction paradox is real.

**Interview key**: Know the pattern taxonomy, when each variant helps, and the self-correction paradox.

???+ eli5 "🧸 Explain Like I'm 5"
    Reflection is like proofreading your own essay before turning it in. The agent generates an answer, then re-reads it with a critical eye and improves it. A stronger version uses a separate "critic" agent — like having a friend review your work instead of reviewing it yourself. The catch: if the agent doesn't know enough to spot its own mistake, asking it to reflect just makes it more confidently wrong.

---

## Intuition — The Peer Review Analogy

Think of how academic writing works. A researcher writes a draft, then either:
- **Reads it themselves** and revises (simple reflection — fast, but you miss your own blind spots).
- **Sends it to a colleague** with a specific rubric ("check the methodology section for statistical validity") and revises based on that feedback (critique-revise loop).
- **Hires an editor** whose whole job is evaluating papers (Evaluator-Optimizer — the editor has specialized expertise and doesn't write).
- **Shows it to two colleagues with opposing views** and synthesizes their critiques (debate/adversarial).
- **Checks it against the journal's style guide** (Constitutional AI — rule-based, not subjective).

The agent versions of these patterns follow the same logic. The more structured the evaluation, the better the output — but the more expensive the loop.

---

## How It Works

### 1. Simple Reflection

The most basic pattern. The same model generates, evaluates, and revises its own output in a single context.

```text
Step 1: Generate initial output
Step 2: Prompt the model to self-evaluate ("What's wrong with this?")
Step 3: If problems found, revise
Step 4: Output final version
```

This is cheap — one model, one context window — but the model tends to rubber-stamp its own work. It's the same brain looking at the same text. Studies show self-reflection often makes outputs *worse* for factual tasks because the model hallucinates errors that weren't there.

**When to use**: Creative writing, brainstorming, low-stakes tasks where a quick polish helps.

**When to avoid**: Factual questions, code correctness, any task where the model's knowledge is the limiting factor.

### 2. Critique-Revise Loop

Separate the critic from the writer. The critic gets a different prompt with specific evaluation criteria. This prevents rubber-stamping because the critic approaches the output cold.

```mermaid
flowchart TD
    G[Generator] -->|Output| C[Critic]
    C -->|Critique + Score| D{Score > threshold?}
    D -->|Yes| O[Final Output]
    D -->|No| R[Revise]
    R --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

```mermaid
sequenceDiagram
    participant G as Generator
    participant C as Critic
    participant J as Judge

    G->>C: Generated output
    C->>C: Score against rubric
    alt Score >= threshold
        C-->>G: Accept
        G->>J: Final output
    else Score < threshold
        C-->>G: Critique + suggestions
        G->>G: Revise
        G->>C: Revised output
        C->>C: Re-evaluate
        C-->>G: Final verdict
        G->>J: Final output
    end
```

The critic returns a structured evaluation — JSON with scores per criterion, specific issues found, and suggested fixes. The generator incorporates this feedback. The loop repeats until the score passes the threshold or max iterations is hit.

```python
import json
from openai import OpenAI
from pydantic import BaseModel
from typing import List, Optional

client = OpenAI()

class CodeCritique(BaseModel):
    correctness: int  # 1-10
    efficiency: int   # 1-10
    style: int        # 1-10
    issues: List[str]
    suggestions: List[str]

GENERATOR_PROMPT = "Write Python code to solve: {task}"

CRITIC_PROMPT = """Evaluate this code on correctness (runs without errors, produces right output),
efficiency (optimal algorithm), and style (PEP 8, readable). Return a structured critique."""

def critique_loop(task: str, max_iterations: int = 3, threshold: int = 8):
    messages = [
        {"role": "system", "content": GENERATOR_PROMPT.format(task=task)},
    ]

    for iteration in range(max_iterations):
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
        )
        code = response.choices[0].message.content

        critique = client.beta.chat.completions.parse(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": CRITIC_PROMPT},
                {"role": "user", "content": code},
            ],
            response_format=CodeCritique,
        )
        result: CodeCritique = critique.choices[0].message.parsed

        avg_score = (result.correctness + result.efficiency + result.style) / 3

        if avg_score >= threshold:
            return code, result, iteration

        messages.extend([
            {"role": "assistant", "content": code},
            {"role": "user", "content": f"Feedback: {result.suggestions}. Revise."},
        ])

    return code, result, max_iterations

# Usage
task = "Write a function to find the longest palindrome substring"
code, critique, iters = critique_loop(task, max_iterations=5, threshold=8)
```

**Key design decisions:**
- **Separate prompts** for generator and critic — the critic should not know what the generator was told
- **Structured critique** — JSON makes it parseable, which enables automated scoring
- **Iteration limit** — always set one, or costs explode
- **Grounding signal** — the example above evaluates code, but the strongest ground truth for code is *test execution*. Use the test runner as the critic when possible

### 3. Evaluator-Optimizer (Anthropic Pattern)

The Evaluator-Optimizer is the critique-revise loop taken to its logical conclusion: two completely separate agents with different system prompts, different rubrics, and different responsibilities.

| Aspect | Critique-Revise Loop | Evaluator-Optimizer |
|--------|---------------------|---------------------|
| Evaluator | Same model, different prompt | Separate agent instance |
| Prompt scope | Both in one context | Fully independent contexts |
| Specialization | Single critique format | Evaluator has its own rubric |
| State | Shared context window | Independent chat histories |
| Cost | Lower | Higher |
| Rubber-stamping risk | Moderate | Low |

The critical difference from simple reflection: the evaluator has its own specialized prompt and rubric. It's not the same model reflecting on its own work — it's a dedicated quality inspector that only knows evaluation criteria, not the original instructions.

**When to use this**: Production systems where quality criteria are well-defined and the cost of a bad output is high. The evaluator can be a different model entirely — use a smaller, cheaper model as the evaluator and a larger model as the generator.

### 4. Multi-Perspective Critique

Evaluate the output from multiple angles, each with a separate prompt. This catches different kinds of errors because each perspective has its own focus.

```text
Perspective 1: "Evaluate for factual accuracy. Cite any claims that seem wrong."
Perspective 2: "Evaluate for completeness. What's missing from this answer?"
Perspective 3: "Evaluate for clarity. Is this understandable to a non-expert?"
```

Synthesize the critiques into a single revision plan. This is more expensive than a single critic but catches a wider range of issues.

### 5. Debate / Adversarial Self-Play

Two LLM personas argue opposite sides of a question. The debate surfaces weaknesses in both positions, and a third model (or the same model as judge) synthesizes the strongest answer.

```mermaid
flowchart TD
    Q[Question] --> A[Proponent LLM]
    Q --> B[Opponent LLM]
    A -->|Argument for| J[Judge LLM]
    B -->|Argument against| J
    J --> S[Synthesized Answer]
    A -.->|Rebuttal| J
    B -.->|Rebuttal| J

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use**: Questions with genuine ambiguity, ethical decisions, strategic analysis. Not useful for factual questions where one side is wrong.

Debate patterns are a specific instance of multi-agent orchestration — see [Multi-Agent Orchestration](multi-agent-orchestration.md) for deeper coverage.

### 6. Constitutional AI Pattern

Instead of a free-form critic, check output against a fixed set of principles or rules. The constitution is a document — a list of rules the output must satisfy.

```text
Constitution for a customer support agent:
1. Never blame the customer
2. Always offer a next step
3. Quote the specific policy, not generalities
4. If unsure, escalate rather than guess
```

After generation, the model checks its own output against each rule. Any violation triggers a targeted revision. This is baked into Anthropic's Claude training process, but you can use the same pattern at inference time for any agent.

---

## When Reflection Helps vs. Hurts

**Reflection helps when:**
- **Writing**: Second-pass polish catches awkward phrasing, inconsistent tone
- **Code generation**: A separate test step validates correctness
- **Analysis**: The model can check its reasoning against stated criteria
- **Translation**: Glossary adherence and tone consistency improve with self-review

**Reflection hurts when:**
- **Simple factual questions**: "What's the capital of France?" — reflection just wastes tokens
- **The model lacks knowledge**: If the model doesn't know the answer, self-critique won't help. It'll hallucinate corrections
- **The evaluation criteria are subjective**: Without a rubric, the critic falls back on generic "this could be better" feedback

### The Self-Correction Paradox

LLMs consistently make answers *worse* through self-reflection on factual and reasoning tasks — unless there's external grounding. A 2024 study showed that self-correction degrades performance on math and factual QA benchmarks because the model introduces new errors or "corrects" things that were already right.

**How to beat the paradox**: Don't ask the model to self-correct from memory. Give it external signals — test execution results, retrieved documents, human feedback, tool outputs. The reflection should be grounded, not navel-gazing.

---

## Interview Angle

**Q: Walk me through a critique-revise loop for code generation.**

A: Generate code, then feed it to a separate critic prompt that evaluates against criteria — correctness, efficiency, style. The critic returns structured JSON scores. If below threshold, feedback goes back to the generator with the critique appended. Loop until threshold or max iterations. The ground truth is test execution, not just the critic's opinion.

**Q: What's the difference between simple reflection and the Evaluator-Optimizer pattern?**

A: Simple reflection uses the same model in the same context window. The evaluator in Evaluator-Optimizer is a completely separate agent instance with its own system prompt, rubric, and chat history. This prevents rubber-stamping and allows the evaluator to specialize — you can even use a different model for each role.

**Q: When would you use multi-perspective critique?**

A: When quality has multiple independent dimensions that are hard to evaluate in one pass — things like factual accuracy, tone, completeness, and legal compliance. Each perspective gets a focused prompt, and you synthesize the results.

**Q: Explain the self-correction paradox.**

A: LLMs often make answers worse when asked to self-correct without external grounding. They introduce new errors or "correct" things that were right. The fix is to ground reflection in external signals — test execution, retrieval, tool outputs — not just the model's own judgment.

**Q: How do you prevent infinite reflection loops?**

A: Always set max iterations (3-5 is usually enough). Use a score threshold that triggers acceptance. On the last iteration, output whatever you have. Log the number of iterations as a quality signal.

**Q: When is Constitutional AI better than a free-form critic?**

A: When rules are well-defined and the cost of violation is high — safety guidelines, brand voice rules, regulatory compliance. The constitution constrains what the critic checks. Free-form critique is better for open-ended creative tasks where rules don't capture quality.

**Q: What model should you use for the critic?**

A: A smaller, cheaper model works surprisingly well for evaluation. GPT-4o-mini or Claude Haiku as critic with GPT-4o or Claude Sonnet as generator is a common cost-effective split. The critic needs good judgment, not broad knowledge.

---

## Common Follow-Up Questions

1. **Does reflection help with chain-of-thought reasoning?**

   Not directly. CoT improves reasoning *during* generation. Reflection evaluates the *output*. They're complementary — use CoT in the generator, reflection on the result.

2. **How do you evaluate the evaluator?**

   Hold out a test set with known-good answers. Measure how often the evaluator correctly accepts good outputs and rejects bad ones. This is a classifier evaluation — precision and recall of the critic.

3. **What about streaming with reflection?**

   Reflection is inherently multi-pass. You can stream the first pass, then revise. The user sees the initial output improve in real-time.

4. **Can you chain multiple reflection passes?**

   Yes, but diminishing returns set in fast. 2-3 passes capture most improvements. Beyond that you're mostly shuffling words.

5. **How does this relate to test-time compute?**

   Reflection is a form of test-time compute scaling. More iterations = more compute = better quality (with diminishing returns). See [Test-Time Compute](../reasoning/test-time-compute.md).

---

## Common Mistakes

- **Same prompt for generator and critic**: The critic needs a different perspective. Same prompt = same blind spots.
- **No iteration limit**: Reflection loops can run forever. Always set max iterations.
- **Rubber-stamping**: The model agrees with itself. Use structured scoring, separate critics, or external grounding.
- **Reflecting on factual questions**: Self-reflection makes factual answers worse. Don't do it.
- **Subjective criteria without a rubric**: "Make it better" is useless. Define what "better" means.
- **Ignoring the loop cost**: Each iteration is another LLM call. For long outputs, reflection can 3-5x the cost.

---

## Walkthrough

???+ example "Step 1: Simple Reflection — Self-Review in One Context"
    The most basic pattern: the same model generates output, then evaluates and revises its own work in a single context window. Prompt: "Generate an answer" → "What's wrong with this?" → revise. Simple reflection is cheap (one model, one context) but prone to rubber-stamping — the model tends to agree with itself. Studies show self-reflection often makes factual answers *worse* because the model hallucinates errors that weren't there. Use for creative writing and brainstorming where a quick polish helps. Avoid for factual questions, code correctness, or any task where the model's knowledge is the limiting factor.

??? example "Step 2: Critique-Revise Loop — Separate Critic Prompt"
    Separate the critic from the generator. The critic gets a different prompt with specific evaluation criteria and approaches the output cold, preventing rubber-stamping. The critic returns structured evaluation (JSON with scores, issues, suggestions). The generator incorporates feedback, and the loop repeats until the score passes a threshold or max iterations is hit. Structured critique is key — JSON makes it parseable for automated scoring. Always set max iterations (3–5) or costs explode. For code generation, the strongest critic is not another LLM but test execution — use actual test results as the evaluation signal.

??? example "Step 3: Evaluator-Optimizer — Independent Agent Specialists"
    Two completely separate agent instances with different system prompts, rubrics, and chat histories. The Evaluator has its own specialized prompt focusing only on evaluation criteria; the Optimizer focuses only on generation. This is the Critique-Revise loop taken to its logical conclusion. The critical difference from simple reflection: the evaluator doesn't know the original instructions — it only knows what "good" looks like. You can use different models for each role: a small cheap model (GPT-4o-mini) as the Evaluator, a large capable model (GPT-4o) as the Optimizer. Use for production systems where quality criteria are well-defined and bad output is costly.

??? example "Step 4: Multi-Perspective & Debate Critique"
    Evaluate output from multiple angles, each with a separate prompt focusing on one dimension: factual accuracy, completeness, clarity, legal compliance, tone. Each perspective catches different kinds of errors because it has a focused lens. Synthesize the critiques into a single revision plan. More expensive than a single critic but catches a wider range of issues. The Debate/Adversarial pattern has two LLMs argue opposite sides of a question, surfacing weaknesses in both positions, with a Judge synthesizing the strongest answer. Use for questions with genuine ambiguity, ethical decisions, and strategic analysis where considering opposing views produces more robust conclusions.

??? example "Step 5: Constitutional AI & The Self-Correction Paradox"
    Instead of a free-form critic, check output against a fixed set of rules or principles — a "constitution." After generation, the model checks its output against each rule. Any violation triggers a targeted revision. The constitution constrains what the critic checks, making it predictable and auditable. Use for safety guidelines, brand voice rules, and regulatory compliance. The Self-Correction Paradox: LLMs consistently make answers *worse* through self-reflection on factual and reasoning tasks without external grounding. The fix: don't ask the model to self-correct from memory. Give it external signals — test execution results, retrieved documents, human feedback, tool outputs. Reflection should be grounded, not navel-gazing.

## Connections

- **Deep Agent architecture**: Reflection is the self-feedback loop that makes Deep Agents autonomous. See [Agent Architectures](agent-architectures.md).
- **Multi-Agent Orchestration**: Debate patterns are a multi-agent reflection variant. See [Multi-Agent Orchestration](multi-agent-orchestration.md).
- **Test-Time Compute**: Reflection scales compute at inference time for better quality. See [Test-Time Compute](../reasoning/test-time-compute.md).
- **Agent Evaluation**: Reflection quality should be measured as part of agent evaluation. See [Agent Evaluation](../evaluation/agent-evaluation.md).
- **Constitutional AI**: Bai et al., 2022 — "Constitutional AI: Harmlessness from AI Feedback." The foundational paper for principle-constrained self-critique.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the critical difference between simple reflection and the Evaluator-Optimizer pattern?", "options": ["Simple reflection uses structured JSON output; Evaluator-Optimizer uses free text", "Evaluator-Optimizer uses two separate agent instances with different prompts and rubrics; simple reflection uses the same model in one context", "Simple reflection requires more iterations than Evaluator-Optimizer", "Evaluator-Optimizer only works with different model providers"], "correct": 1, "explanation": "Simple reflection has the same model evaluate its own work in a shared context window. Evaluator-Optimizer uses completely separate agent instances — the evaluator has its own prompt, rubric, and chat history. This prevents rubber-stamping and allows each agent to specialize."}, {"question": "What is the self-correction paradox?", "options": ["LLMs always improve their answers through self-reflection", "LLMs often make answers worse when asked to self-correct without external grounding", "Self-reflection works for code but not for writing", "The paradox is that more reflection always costs more but never improves quality"], "correct": 1, "explanation": "Studies show that self-reflection degrades performance on factual and reasoning tasks because the model introduces new errors or corrects things that were already right. The fix is to ground reflection in external signals — test execution, retrieval, human feedback — rather than asking the model to self-correct from memory."}, {"question": "In a critique-revise loop for code generation, what is the strongest grounding signal for the critic?", "options": ["The model&#39;s own judgment of code quality", "Execution of unit tests against the generated code", "A second LLM trained specifically on code", "The user&#39;s description of what correct output looks like"], "correct": 1, "explanation": "Test execution is the most objective grounding signal for code correctness. The critic can evaluate style and efficiency, but the ground truth of whether the code actually works comes from running tests. Use the test runner as the primary critic when available."}, {"question": "When should you use Constitutional AI instead of a free-form critic?", "options": ["Always — Constitutional AI is strictly better than free-form critique", "When rules are well-defined and violations are costly — safety guidelines, brand voice, regulatory compliance", "Only when using Anthropic models, since Constitutional AI is Claude-specific", "When the task is creative writing with subjective quality criteria"], "correct": 1, "explanation": "Constitutional AI works best when you have a fixed set of rules that the output must satisfy. The constitution constrains what the critic checks, making evaluation consistent and auditable. Free-form critique is better for open-ended tasks where rules don&#39;t capture quality."}, {"question": "How many reflection iterations are typically worth running before diminishing returns set in?", "options": ["10-15 iterations for best quality", "2-3 iterations capture most improvements", "Exactly 1 iteration is optimal", "Iterations should continue until the score stops improving, regardless of count"], "correct": 1, "explanation": "2-3 passes capture most improvements. Beyond that you are mostly shuffling words or introducing new errors. Always set a max iteration limit (5 is a hard ceiling) to control costs. Each iteration adds another LLM call, so the cost multiplies linearly."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="reflection-patterns" data-cards='[{"front": "What are the main reflection patterns for LLM agents?", "back": "Simple reflection (same model self-evaluates), Critique-Revise loop (separate critic prompt), Evaluator-Optimizer (two independent agent instances), Multi-Perspective Critique, Debate/Adversarial, and Constitutional AI."}, {"front": "What is the critical difference between simple reflection and Evaluator-Optimizer?", "back": "Simple reflection uses the same model in the same context window to evaluate its own output. Evaluator-Optimizer uses two completely separate agent instances with different prompts, rubrics, and chat histories."}, {"front": "What is the self-correction paradox?", "back": "LLMs often make answers worse when asked to self-correct without external grounding because they introduce new errors or correct things that were already right. The fix is to ground reflection in external signals like test results or retrieved documents."}, {"front": "How do you prevent infinite reflection loops?", "back": "Always set max iterations (3-5 typically), use a score threshold to trigger acceptance, and output the current version on the last iteration regardless of score. Log iteration count as a quality signal."}, {"front": "When is Constitutional AI better than a free-form critic?", "back": "When rules are well-defined and the cost of violation is high — safety guidelines, brand voice rules, and regulatory compliance. The constitution constrains the critic to check specific rules, making it predictable and auditable."}, {"front": "What model should you use for the critic role?", "back": "A smaller, cheaper model like GPT-4o-mini or Claude Haiku works surprisingly well. The critic needs good judgment and evaluation capability, not broad knowledge. This split reduces cost compared to using a large model for both roles."}, {"front": "What is rubber-stamping and how do you prevent it?", "back": "Rubber-stamping is when the model agrees with its own output because it lacks a fresh perspective. Prevent by using a separate critic with a different prompt, structured JSON scoring, and external grounding signals."}, {"front": "When does reflection help vs hurt?", "back": "Helps with writing, code generation, analysis, and translation where a second-pass polish catches errors. Hurts with simple factual questions and when the model lacks the knowledge to self-correct."}, {"front": "What is multi-perspective critique?", "back": "Evaluating output from multiple angles each with a focused prompt — factual accuracy, completeness, clarity, tone, legal compliance. Each perspective catches different errors, and the critiques are synthesized into a revision plan."}, {"front": "How does reflection relate to test-time compute?", "back": "Reflection is a form of test-time compute scaling: more iterations equal more compute equals better quality, with diminishing returns. Each iteration adds another LLM call, making cost multiply linearly with iterations."}]'></div>
