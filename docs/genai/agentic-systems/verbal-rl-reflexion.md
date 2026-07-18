---
title: "Verbal RL & Reflexion"
tags:
  - agentic-systems
  - reasoning
  - self-improvement
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Verbal RL & Reflexion

## TL;DR

Verbal reinforcement learning replaces numeric gradients with natural language feedback. Instead of updating weights, the agent stores textual reflections — "I failed because I used the wrong API parameter" — and retrieves them on similar future tasks to avoid repeating mistakes. Reflexion (Shinn et al., 2023) formalizes this into a three-component loop: Actor (generates actions), Evaluator (scores outcomes), and Memory (stores verbal reflections). This works when the feedback is rich enough to generalize — a test failure message like "KeyError: 'username'" yields a reflection the agent can reuse — but fails when feedback is too sparse or too noisy. The trade-off: verbal RL trades the precision of gradient updates for the flexibility of language-based generalization across diverse tasks.

**Interview key**: Explain the Reflexion loop, compare verbal RL to classic RL, and discuss when textual feedback beats numeric rewards.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're learning to ride a bike. Numeric RL is like a robot that tries a million times and gets a score each time (0 for falling, 10 for riding). Verbal RL is like having a coach who says, "You fell because you turned the handlebars too sharply. Next time, turn slower." You don't need to fall a million times — you just need one good piece of advice. Reflexion is the name for that coach's notebook where it writes down every lesson learned.

---

## Intuition — The Coach and Athlete

Think of a sports coach (Evaluator) watching an athlete (Actor) perform. After each attempt, the coach gives detailed feedback: "Your elbow was bending on the follow-through. That caused the ball to veer left. Keep your arm straight next time." The athlete remembers this feedback and adjusts on the next attempt.

Classic RL is like giving the athlete only a score: "+5 points." The athlete has to figure out what went wrong from the score alone — which takes many more attempts. Verbal RL is the coach's natural language feedback: rich, specific, and directly actionable.

```mermaid
flowchart TD
    A[Actor: Generate action/trajectory] --> E[Environment: Execute action]
    E --> Eval[Evaluator: Score + critique]
    Eval --> M{Memory: Store reflection}
    M -->|"Success? Stop"| Done[Task Complete]
    M -->|"Failed? Retrieve similar reflections"| A
    M --> Ref[Reflection Memory<br/>Past experiences]
    Ref -.->|"Context for next attempt"| A

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. The Reflexion Agent Architecture

Reflexion has three core components:

- **Actor**: A language model that generates actions. Given the task, current state, and relevant past reflections, it decides what to do next.
- **Evaluator**: Scores the Actor's trajectory. Binary pass/fail, score 0–1, or structured critique. The Evaluator can be a separate LLM, a heuristic (e.g., test pass rate), or human feedback.
- **Memory**: Stores reflections — structured text summaries of what went wrong and how to fix it. Retrieved on future attempts using semantic similarity to the current failure.

```text
Actor: "Search for the API documentation for stripe.charges.create"
Evaluator: "FAIL — the API requires a source parameter that was missing"
Reflection (stored): "When calling stripe.charges.create, always include a source
parameter. Check the Stripe API docs for required parameters before generating code."
```

### 2. Verbal RL vs. Numeric RL

| Aspect | Numeric RL | Verbal RL |
|---|---|---|
| Feedback signal | Scalar reward (e.g., 0.7) | Natural language critique |
| Update mechanism | Weight update (gradient) | Reflection stored in memory |
| Generalization | Learned policy transfers to similar states | Reflection retrieved for semantically similar tasks |
| Sample efficiency | Low — needs 1000s of episodes | High — 1–5 episodes can produce useful reflections |
| Noise robustness | High — averages over many trials | Low — one bad reflection can poison future attempts |
| Interpretability | Black box policy | Transparent reasoning traces |

### 3. The Self-Correction Loop in Detail

The loop runs as follows:

1. **Trajectory generation**: The Actor produces a sequence of actions over $T$ steps.
2. **Evaluation**: The Evaluator assigns a score $r \in [0, 1]$ and a critique $c$.
3. **Threshold check**: If $r \geq \theta$, mark success. If $r < \theta$ and attempts $< N_{\text{max}}$:
   - Reflect: Generate a reflection from the critique and trajectory.
   - Store: Save reflection to memory with semantic embedding.
   - Retrieve: Find the top-$k$ most similar past reflections.
   - Retry: Feed task + retrieved reflections back to the Actor.
4. **Termination**: Return best trajectory or mark as failed after $N_{\text{max}}$ attempts.

```python
# Pseudocode for the Reflexion loop
def reflexion_loop(task, actor, evaluator, memory, max_attempts=3):
    best_score = 0
    best_output = None

    for attempt in range(max_attempts):
        reflections = memory.retrieve_similar(task, k=3)
        trajectory = actor.generate(task, reflections)
        score, critique = evaluator.evaluate(trajectory)

        if score > best_score:
            best_score = score
            best_output = trajectory

        if score >= THRESHOLD:
            break

        reflection = actor.reflect(trajectory, critique)
        memory.store(task, reflection)

    return best_output
```

---

## Key Equations

### Reflection Utility Function

The value of a reflection $r$ for future task $t$ depends on its semantic similarity to the current failure context:

$$U(r, t) = \text{sim}(\text{emb}(r), \text{emb}(t)) \cdot \text{success rate}(r)$$

<!-- eli5-skip: explained in prose above -->

Read this as: a reflection is useful if it's semantically related to the current task AND came from a successful correction. Storing reflections from failed corrections adds noise.

| Symbol | Meaning |
|---|---|
| $U(r, t)$ | Utility of reflection $r$ for task $t$ |
| $\text{emb}(\cdot)$ | Text embedding function |
| $\text{sim}(\cdot, \cdot)$ | Cosine similarity |
| $\text{success rate}(r)$ | Fraction of past retrievals of $r$ that led to success |

**Mini-example:** Two reflections: "add error handling for 404 responses" and "use async/await". Task is "build a web scraper". Similarity scores: 0.85 vs. 0.40. Success rates: 0.7 vs. 0.9. Utilities: 0.595 vs. 0.36. The 404 reflection is more useful even with a lower success rate because it's more relevant.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a notebook with lessons you learned. When you face a new problem, you look through the notebook for lessons that match. A lesson about "handling broken toys" is more useful for fixing a broken toy than a lesson about "riding a bike." But if the "broken toys" lesson never actually worked when you tried it before, it's not very useful either. The best lesson is one that matches the problem AND has worked before.

### Expected Improvement Per Attempt

The probability of success after $n$ Reflexion attempts:

$$P(\text{success} \mid n) = 1 - \prod_{i=1}^{n} (1 - p_i)$$

<!-- eli5-skip: explained in prose above -->

where $p_i$ is the success probability of attempt $i$, which increases as better reflections are retrieved.

| Symbol | Meaning |
|---|---|
| $p_i$ | Probability of success on attempt $i$ |
| $n$ | Number of Reflexion attempts |
| $P(\text{success} \mid n)$ | Cumulative success probability after $n$ attempts |

**Mini-example:** Base success rate $p_1 = 0.3$. After one reflection, $p_2 = 0.6$. After two reflections, $p_3 = 0.8$. Cumulative: $1 - (0.7 \times 0.4 \times 0.2) = 1 - 0.056 = 0.944$.

???+ eli5 "🧸 Explain Like I'm 5"
    Each time you try, you get a little better because you learn from the last mistake. First try: 30% chance of getting it right. After learning from that mistake: 60% chance. After another lesson: 80% chance. The chance of getting it right after three tries is very high — like 94% — because you keep getting better each time.

---

## Code Implementation

### Reflexion Agent with Semantic Reflection Memory

```python
import json
import numpy as np
from openai import OpenAI
from typing import List, Tuple, Optional

client = OpenAI()

class ReflectionMemory:
    def __init__(self):
        self.reflections: List[Tuple[str, str, float]] = []  # (task, reflection, embedding)

    def store(self, task: str, reflection: str):
        resp = client.embeddings.create(
            model="text-embedding-3-small", input=f"{task}: {reflection}"
        )
        emb = resp.data[0].embedding
        self.reflections.append((task, reflection, emb))

    def retrieve_similar(self, task: str, k: int = 3) -> List[str]:
        if not self.reflections:
            return []

        resp = client.embeddings.create(
            model="text-embedding-3-small", input=task
        )
        query_emb = resp.data[0].embedding

        scores = []
        for _, reflection, ref_emb in self.reflections:
            sim = np.dot(query_emb, ref_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(ref_emb)
            )
            scores.append(sim)

        top_k = np.argsort(scores)[-k:][::-1]
        return [self.reflections[i][1] for i in top_k]

class ReflexionAgent:
    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.memory = ReflectionMemory()
        self.attempts = 0
        self.max_attempts = 3

    def act(self, task: str, reflections: List[str]) -> str:
        reflection_context = "\n".join(
            [f"Past lesson: {r}" for r in reflections]
        )
        system_prompt = (
            "You are an agent that improves through self-reflection. "
            "Use past lessons to avoid repeating mistakes."
        )
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Task: {task}\n\n{reflection_context}"},
            ],
        )
        return resp.choices[0].message.content

    def reflect(self, task: str, trajectory: str, critique: str) -> str:
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": (
                    f"Task: {task}\nMy attempt: {trajectory}\n"
                    f"Critique: {critique}\n\n"
                    "Generate a specific, actionable lesson I can apply next time."
                )},
            ],
        )
        return resp.choices[0].message.content

    def run(self, task: str) -> Tuple[str, int]:
        best_output = ""
        best_score = 0.0

        for attempt in range(self.max_attempts):
            reflections = self.memory.retrieve_similar(task)
            trajectory = self.act(task, reflections)

            # Simple evaluator: ask the model to score 0-1
            eval_resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": (
                        f"Score this response (0.0 to 1.0) for correctness "
                        f"and completeness. Return only a number.\n\nTrajectory: {trajectory}"
                    )},
                ],
            )
            score = float(eval_resp.choices[0].message.content.strip())

            if score > best_score:
                best_score = score
                best_output = trajectory

            if score >= 0.8:
                break

            critique = eval_resp.choices[0].message.content
            reflection = self.reflect(task, trajectory, critique)
            self.memory.store(task, reflection)

        return best_output, best_score

agent = ReflexionAgent()
result, score = agent.run("Write a Python function that merges two sorted lists")
print(f"Score: {score:.2f}\n{result}")
```

---

## Interview Angle

Interviewers ask about verbal RL to test your understanding of non-gradient learning and self-improvement architectures.

!!! info "What Interviewers Want to Hear"
    - **When verbal RL works**: Tasks with rich error signals (test failures, compiler errors, human feedback) that can be distilled into reusable lessons.
    - **The memory design**: Embedding-based retrieval, deduplication of similar reflections, decay of stale reflections.
    - **Failure mode**: Reflection quality degradation — bad reflections can poison future attempts. Validate reflections before storing.

**Common question phrasings:**

1. "Design an agent that improves at code generation over time without fine-tuning. How does Reflexion help?"
2. "Compare verbal RL to fine-tuning for improving agent performance. When would you use each?"
3. "Your agent keeps repeating the same mistake despite storing reflections. Diagnose the problem."
4. "How do you prevent reflection memory from growing unbounded? Design a retrieval and eviction policy."
5. "Walk me through how you'd evaluate whether adding Reflexion actually improves your agent."
6. "What happens if the Evaluator keeps giving bad critiques? How do you detect and mitigate this?"
7. "Design a multi-agent system where agents share reflections. How do you handle conflicting lessons?"
8. "Compare Reflexion to the Tree of Thoughts approach for self-improvement."

## Common Mistakes

- **Storing every reflection**: Memory saturates with redundant or conflicting advice. Deduplicate by semantic similarity (cosine > 0.95 = duplicate) and validate reflections before storage.
- **No reflection quality check**: The self-reflection generates a useless lesson: "I should have tried harder." Filter reflections for actionability — does it tell the agent what to do differently?
- **Over-relying on the same reflections**: Retrieved reflections dominate the context window, crowding out task-specific instructions. Limit retrieval to 3–5 reflections and include a recency booster.
- **Ignoring reflection decay**: A reflection correct six months ago may be obsolete. Implement time-based decay in retrieval scoring.
- **Evaluator = Actor**: Using the same model for both generation and evaluation leads to blind spots. Use different system prompts or a stronger model for evaluation.

## Connections

- **Prerequisite:** [Reflection Patterns](reflection-patterns.md) — Reflexion uses the critique-revise loop as its core mechanism.
- **Related:** [Self-Refine](self-refine.md) — Contrast Reflexion's memory-based approach with single-turn self-refinement.
- **Related:** [Memory Architectures](memory-architectures.md) — Reflection memory is a specialized form of episodic memory.
- **Related:** [Self-Improving Agents](self-improving-agents.md) — Reflexion is a specific instance of the broader self-improvement paradigm.
- **Paper:** [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) — Shinn et al., 2023.
- **Next:** [Tree Search Agents](tree-search-agents.md) — Instead of iterative refinement, explore multiple reasoning paths in parallel.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core difference between verbal RL and numeric RL?", "options": ["Verbal RL uses images; numeric RL uses text", "Verbal RL uses natural language feedback to generate reflections; numeric RL uses scalar rewards for weight updates", "Verbal RL is slower than numeric RL", "Verbal RL only works for code generation tasks"], "correct": 1, "explanation": "Verbal RL replaces numeric rewards with natural language critiques. The agent stores these critiques as textual reflections and retrieves them on future similar tasks. This enables sample-efficient learning without weight updates."}, {"question": "What are the three components of the Reflexion architecture?", "options": ["Planner, Executor, Replanner", "Actor, Evaluator, Memory", "Generator, Critic, Judge", "Retriever, Reader, Writer"], "correct": 1, "explanation": "Reflexion consists of an Actor (generates actions), an Evaluator (scores outcomes and produces critiques), and Memory (stores reflections for future retrieval). This three-component loop enables iterative self-improvement."}, {"question": "When is verbal RL most likely to outperform numeric RL?", "options": ["When the task requires millions of trials to converge", "When the feedback signal is rich and actionable, like test failure messages", "When the reward function is easy to specify mathematically", "When the agent has unlimited compute budget"], "correct": 1, "explanation": "Verbal RL excels when feedback is rich and specific (compiler errors, test failures, human critique). A single good reflection can prevent infinite bad attempts. Numeric RL needs many trials because a scalar reward doesn&#39;t explain what went wrong."}, {"question": "What is the danger of storing every reflection without deduplication?", "options": ["The agent runs out of disk space", "The memory becomes saturated with redundant or conflicting advice, degrading retrieval quality", "The reflections expire and cause runtime errors", "The Evaluator stops generating new reflections"], "correct": 1, "explanation": "Without deduplication, the same lesson gets stored dozens of times with slightly different phrasings. Retrieval becomes noisy — conflicting advice crowds out the signal. Deduplicate by semantic similarity (cosine > 0.95 = duplicate) and validate each reflection for actionability before storing."}, {"question": "How should the Evaluator be designed to maximize verbal RL quality?", "options": ["Use the same model and prompt as the Actor", "Use a different system prompt or a stronger model, with a structured rubric for evaluation", "Use a human for every evaluation", "Skip the Evaluator and use the Actor&#39;s self-assessment"], "correct": 1, "explanation": "The Evaluator should be distinct from the Actor — ideally a different system prompt with a structured scoring rubric. Using the Actor as Evaluator leads to blind spots and rubber-stamping. The Evaluator needs specific criteria (correctness, completeness, safety) to produce useful reflections."}]'></div>

