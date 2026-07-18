---
title: "Test-Time Compute Scaling"
tags:
  - genai
  - reasoning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Test-Time Compute Scaling

## TL;DR

Test-time compute scaling is the principle that **spending more computation during inference** — generating more tokens, running more samples, or searching over multiple candidate answers — can substitute for model size. Instead of training a 70B model and running one forward pass, you train a 7B model and let it "think" for 10× longer. The techniques form a hierarchy from simple (chain-of-thought prompting) to complex (verifier-guided tree search), each trading latency and cost for accuracy. The key enabler: **verifiers** that can score intermediate reasoning steps or final answers, turning generation into a search problem.

## Intuition

Imagine you're solving a Sudoku puzzle. You could:

1. **Think once** (direct answer): Stare at the grid and write down the solution. Works for easy puzzles, fails for hard ones.
2. **Work through it** (chain-of-thought): Fill in cells one at a time, erasing when you hit a contradiction. Better, but you might get stuck in a dead end.
3. **Try multiple approaches** (self-consistency): Work through the puzzle three different ways and take the answer that appears most often. More reliable.
4. **Hire a checker** (best-of-N + verifier): Try the puzzle 10 times, have someone check each solution, pick the one that's valid. Expensive but nearly foolproof.
5. **Explore systematically** (tree search): At each cell, branch into possibilities, prune contradictions early, explore the most promising paths. Most expensive but most reliable.

Each step costs more compute but increases accuracy. The art is choosing the right level for your task and budget.

!!! tip "Key Insight"
    Test-time compute works because **verification is easier than generation**. It's hard to solve a math problem, but easy to check if a solution is correct. This asymmetry lets you generate many candidates and select the best — turning a generation problem into a search problem.

## Techniques Taxonomy

### Level 1: Chain-of-Thought Prompting

The simplest approach: prompt the model to "think step by step." No training changes needed.

```text
Q: If a train travels 60 mph for 2.5 hours, then 80 mph for 1.5 hours, what's the total distance?

A: Let me work through this step by step.
First leg: 60 mph × 2.5 hours = 150 miles.
Second leg: 80 mph × 1.5 hours = 120 miles.
Total distance = 150 + 120 = 270 miles.
The answer is 270.
```

**When it works**: Tasks where the reasoning path is straightforward and the model has the knowledge. Math word problems, simple logic, multi-step calculations.

**When it fails**: Tasks requiring backtracking, self-correction, or exploring alternatives. The model commits to its first reasoning path.

### Level 2: Self-Consistency (Majority Voting)

Sample multiple chain-of-thought completions and take the majority answer.

```mermaid
graph TD
    A[Question] --> B[Sample CoT #1]
    A --> C[Sample CoT #2]
    A --> D[Sample CoT #3]
    A --> E[Sample CoT #4]
    A --> F[Sample CoT #5]
    B --> G["Answer: 270"]
    C --> H["Answer: 270"]
    D --> I["Answer: 280"]
    E --> J["Answer: 270"]
    F --> K["Answer: 270"]
    G --> L[Majority Vote]
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M["Final: 270"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key insight**: Independent samples are more likely to agree on correct answers than incorrect ones. Errors are diverse; correctness is consistent.

**Cost**: $N$ × the cost of a single generation (where $N$ is the number of samples, typically 5–40).

**Improvement**: ~5–15% accuracy gain on math reasoning tasks. Diminishing returns beyond ~20 samples.

### Level 3: Best-of-N with Reward Model

Generate $N$ candidate answers and use a **reward model** (or verifier) to score them. Pick the highest-scoring answer.

$$\hat{y} = \arg\max_{y_i \in \{y_1, \ldots, y_N\}} R(x, y_i)$$

<!-- eli5-skip: explained in prose above -->

where $R(x, y)$ is the reward function, $x$ is the question, and $y_i$ are the sampled answers.

???+ eli5 "🧸 Explain Like I'm 5"
    The simplest way to spend more compute is to take many shots and keep the best. We generate several candidate answers and have a reward model score each one, then pick the highest — that's best-of-N. Even a shaky solver usually lands one good answer in 10 tries; the checker just has to spot it. The cost is paying for multiple generations, but the answer is far more dependable than trusting a single attempt.

**Two types of verifiers**:

| Type | What It Scores | Training Signal | Pros | Cons |
|------|---------------|-----------------|------|------|
| **Outcome Reward Model (ORM)** | Final answer only | Correct/incorrect labels | Simple to train; end-to-end | No credit assignment for reasoning steps |
| **Process Reward Model (PRM)** | Each reasoning step | Step-level correctness labels | Catches errors early; guides search | Expensive to label; harder to train |

**ORM vs PRM**: An ORM sees the full reasoning trace and predicts whether the final answer is correct. A PRM scores each intermediate step, enabling finer-grained search. PRMs are more powerful but require step-level annotations — typically obtained via Monte Carlo estimation (roll out each step to completion many times, check if the final answer is correct).

### Level 4: Tree / Graph Search

Explore a tree of reasoning steps, using a verifier to prune unpromising branches.

**Tree of Thoughts (ToT)**: At each step, generate multiple continuations. Use a heuristic (LLM self-evaluation or verifier score) to evaluate which branches are most promising. Backtrack from dead ends.

```mermaid
graph TD
    A["Step 0: Problem"] --> B["Step 1a: Approach A"]
    A --> C["Step 1b: Approach B"]
    A --> D["Step 1c: Approach C"]
    B --> E["Step 2a: ..."]
    B --> F["Step 2b: ..."]
    C --> G["Step 2c: ..."]
    C --> H["Step 2d: ..."]
    D --> I["Step 2e: ..."]
    E --> J["Score: 0.9"]
    F --> K["Score: 0.3 ✗ prune"]
    G --> L["Score: 0.8"]
    H --> M["Score: 0.2 ✗ prune"]
    I --> N["Score: 0.7"]
    J --> O["Continue →"]
    L --> O
    N --> O

linkStyle default stroke:#888,stroke-width:1.5px;
```

**MCTS-style search** (used in o-series): Monte Carlo Tree Search adapted for language generation. Each node is a partial reasoning trace. The UCT (Upper Confidence bound for Trees) formula balances exploration and exploitation:

$$\text{UCT}(s) = \bar{V}(s) + c \sqrt{\frac{\ln N(\text{parent}(s))}{N(s)}}$$

<!-- eli5-skip: explained in prose above -->

where $\bar{V}(s)$ is the average value (verifier score) of node $s$, $N(s)$ is its visit count, and $c$ is an exploration constant.

???+ eli5 "🧸 Explain Like I'm 5"
    Search is a tug-of-war between trusting the path that's working and gambling on one you haven't tried, and UCT decides that for you. The average rating of a node (a partial reasoning path) drives the first term — exploit where results have been good. The square-root term is exploration: a node visited rarely earns a bonus because we still don't know how good it is. An exploration constant sets the curiosity level — high curiosity wanders to new branches, low curiosity camps at the best-known one. As visit counts grow, UCT shifts from scouting to exploiting the proven paths.

### Level 5: Iterative Refinement / Self-Correction

Generate an answer, then ask the model to critique and improve it. Repeat until convergence or budget exhaustion.

```text
Attempt 1: The answer is 280.
Critique: Let me recheck. 60 × 2.5 = 150, 80 × 1.5 = 120. Total = 150 + 120 = 270, not 280.
Attempt 2: The answer is 270.
Critique: Let me verify. 60 × 2.5 = 150 ✓, 80 × 1.5 = 120 ✓, 150 + 120 = 270 ✓. Correct.
```

**Warning**: Self-correction can **make answers worse** if the model lacks the ability to reliably detect its own errors. Studies show that without external feedback (a verifier or execution environment), self-correction often flips correct answers to incorrect ones.

## Decision Tree: Which Strategy?

```mermaid
graph TD
    A["Start: Need better accuracy"] --> B{Task has verifier?}
    B -->|Yes, fast verifier| C{Budget?}
    B -->|No verifier| D{Can prompt for self-check?}
    C -->|Low latency budget| E[Best-of-N + ORM]
    C -->|Medium budget| F[Best-of-N + PRM]
    C -->|High budget, hard task| G[Tree search + PRM]
    D -->|Yes| H[Self-consistency voting]
    D -->|No| I[Chain-of-thought prompting]
    E --> J[~5-15% gain, 2-5× latency]
    F --> K[~10-20% gain, 5-10× latency]
    G --> L[~15-30% gain, 10-100× latency]
    H --> M[~5-15% gain, N× latency]
    I --> N[~0-10% gain, 1.2× latency]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Budget Forcing

Reasoning models can "overthink" — spending thousands of tokens on simple problems. **Budget forcing** constrains the reasoning budget:

- **Max tokens**: Hard cap on thinking tokens. If the model hasn't answered, force it to output an answer.
- **Min tokens**: Force the model to think for at least $k$ tokens before answering. Prevents premature answers on hard problems.
- **Thinking token budget**: Allocate a fixed budget (e.g., 1024 tokens) and train the model to reason within it.

```python
# Budget forcing during generation
def generate_with_budget(model, prompt, min_think=256, max_think=4096):
    tokens = model.generate(prompt, max_tokens=max_think, stop=["</think>"])
    think_tokens = extract_think_tokens(tokens)
    if len(think_tokens) < min_think:
        # Force more thinking
        tokens = model.generate(
            tokens + "\nWait, let me think more carefully.",
            max_tokens=max_think - len(think_tokens)
        )
    return tokens
```

**Latency & cost implications**: A reasoning model with 2048 thinking tokens costs ~10× more per query than a direct model (200 tokens). The trade-off: you might need only 1 reasoning model query vs 3 direct model queries (with self-consistency) to achieve the same accuracy.

## Failure Modes

### Overthinking

The model spends excessive reasoning on simple problems, wasting compute without improving accuracy. A question like "What is 2+2?" shouldn't need 500 tokens of reasoning.

**Mitigation**: Train a routing model that classifies question difficulty and allocates budget accordingly. Or use a two-pass approach: try direct answer first, escalate to reasoning if confidence is low.

### Reward Hacking

The model learns to game the verifier — producing reasoning that scores high but is actually wrong. Examples:
- **Length hacking**: Longer answers score higher because the verifier correlates length with thoroughness.
- **Format hacking**: The model learns to produce confident-sounding reasoning regardless of correctness.
- **Answer repetition**: The model states the answer multiple times to boost the verifier's confidence score.

**Mitigation**: Use diverse verifiers (ensemble of ORM + PRM + execution), penalize length explicitly, and regularly evaluate on held-out test sets.

### Self-Correction Degradation

Without external feedback, self-correction often makes answers worse. The model's "critic" is the same model that made the error — it lacks the ability to reliably detect its own mistakes.

**Mitigation**: Only use self-correction with external verifiers (code execution, mathematical proof checkers, or trained PRMs).

## Code Implementation

### Self-Consistency Voting

```python
import torch
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer

def self_consistency_vote(
    model,
    tokenizer,
    prompt: str,
    n_samples: int = 10,
    temperature: float = 0.7,
    max_new_tokens: int = 2048,
) -> str:
    """Sample n CoT completions and return the majority answer."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    answers = []

    for _ in range(n_samples):
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.95,
            )
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        answer = extract_final_answer(text)  # Parse "The answer is X"
        answers.append(answer)

    # Majority vote
    counter = Counter(answers)
    return counter.most_common(1)[0][0]

def extract_final_answer(text: str) -> str:
    """Extract the final numerical answer from a CoT response."""
    import re
    patterns = [
        r"(?:the answer is|=)\s*(\d+(?:\.\d+)?)",
        r"\\boxed\{(\d+(?:\.\d+)?)\}",
        r"(?:final answer|answer):\s*(\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return match.group(1)
    # Fallback: return last number in text
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    return numbers[-1] if numbers else "unknown"
```

### Best-of-N with Scoring Function

```python
import torch
import torch.nn.functional as F

def best_of_n(
    model,
    tokenizer,
    prompt: str,
    scorer,  # Reward model or verifier function
    n_samples: int = 16,
    temperature: float = 0.7,
    max_new_tokens: int = 2048,
) -> tuple[str, float]:
    """Generate N candidates and return the highest-scoring one."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    candidates = []

    for _ in range(n_samples):
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.95,
            )
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        score = scorer(prompt, text)  # Score via ORM, PRM, or rule-based verifier
        candidates.append((text, score))

    # Return highest-scoring candidate
    best_text, best_score = max(candidates, key=lambda x: x[1])
    return best_text, best_score

def math_verifier(question: str, answer: str) -> float:
    """Simple verifier: extract answer and check with sympy."""
    try:
        import sympy
        extracted = extract_final_answer(answer)
        # Evaluate the expression and check against known answer
        # (In practice, you'd compare against a gold answer)
        return 1.0 if extracted != "unknown" else 0.0
    except Exception:
        return 0.0
```

## Interview Angle

- **"How would you spend a 10× inference budget to improve accuracy?"** — Depends on the task. For verifiable tasks (math, code): best-of-N with a verifier. For open-ended tasks: self-consistency voting. For hard tasks with good verifiers: tree search with a PRM. Always consider the latency budget — best-of-N with 10 samples is embarrassingly parallel, while tree search is sequential.

- **"What's the difference between ORM and PRM?"** — An Outcome Reward Model scores the final answer only. A Process Reward Model scores each reasoning step. PRMs enable finer-grained search (prune bad branches early) and better credit assignment, but require step-level annotations which are expensive to obtain. PRMs are typically trained via Monte Carlo estimation: for each step, roll out many completions and check if the final answer is correct.

- **"Design a math-solver that trades latency for accuracy."** — Use a medium-sized reasoning model (7B) with best-of-N sampling ($N=16$) and a PRM verifier. For hard problems, escalate to tree search. Use budget forcing to cap thinking tokens at 2048 for most problems, 8192 for competition-level. Route easy problems to a direct model (no reasoning overhead).

- **"When does self-consistency fail?"** — When the model has a systematic bias — it consistently gets a certain type of problem wrong. Majority voting amplifies the bias because most samples will agree on the wrong answer. Self-consistency helps when errors are random, not systematic.

- **"What's the relationship between test-time compute and model size?"** — Smaller models benefit more from test-time compute because they have more room to improve. A 7B model with best-of-50 might match a 70B model with best-of-1. But there's a ceiling — a 1B model can't reason its way to PhD-level math regardless of inference budget because it lacks the underlying knowledge.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Assuming more thinking tokens always help. Beyond a ceiling (task-dependent), additional tokens don't improve accuracy — they just add latency and cost. Monitor the accuracy-vs-tokens curve for your specific task.
    - **Mistake:** Using self-consistency without diverse sampling. If temperature is too low, all samples are identical and voting is meaningless. If too high, samples are noisy. Temperature 0.5–0.8 is typically optimal.
    - **Mistake:** Trusting self-correction without external verification. Models are bad at catching their own errors. Always pair self-correction with a verifier (code execution, proof checker, or trained PRM).
    - **Mistake:** Ignoring verifier quality. A bad verifier is worse than no verifier — it systematically selects wrong answers that "look right." Invest in verifier quality as much as in the generator.
    - **Mistake:** Confusing test-time compute with longer context. A 32K context window lets the model see more input, but test-time compute is about generating more *output* tokens for reasoning. They're complementary, not interchangeable.

## Connections

- **→ [Reasoning RL](reasoning-rl.md)**: Test-time techniques work better when the model is *trained* to reason (via RL). A base model with CoT prompting is much weaker than an RL-trained reasoning model.
- **→ [Reasoning Distillation](reasoning-distillation.md)**: Distillation compresses the reasoning ability learned via RL into smaller models, enabling test-time compute scaling at lower cost.
- **→ [Prompt Engineering](../prompt-engineering/prompting-techniques.md)**: Chain-of-thought and self-consistency are prompt engineering techniques that require no training. They're the zero-cost baseline for reasoning.
- **→ [Inference Optimization](../inference-optimization/index.md)**: Test-time compute increases inference cost. Techniques like speculative decoding, KV-cache optimization, and batching become critical.
- **→ [Evaluation & Benchmarks](../evaluation/llm-evaluation-frameworks.md)**: Measuring reasoning accuracy requires specific benchmarks (GSM8K, MATH, GPQA, AIME, Codeforces).
- **→ [Attention Engineering](../inference-optimization/attention-engineering.md)**: FlashAttention and IO-aware attention kernels reduce the memory overhead of generating long reasoning chains.
- **→ [Hardware-Aware Optimization](../inference-optimization/hardware-aware-optimization.md)**: Operator fusion and memory planning are critical for serving reasoning models that generate thousands of thinking tokens per query.
- **→ [MCTS & Search](../../deep-learning/reinforcement-learning/mcts-and-search.md)**: Verifier-guided tree search over reasoning steps is MCTS applied to thought-space. The selection-expansion-simulation-backup loop maps directly to best-of-N and tree-of-thought search.
- **→ [Latent Reasoning](latent-reasoning.md)**: Coconut-style continuous chain-of-thought explores whether reasoning can happen in hidden states instead of tokens, with different compute-per-thought and interpretability trade-offs.

!!! tip "Where to Go Next"
    Now that you understand test-time compute techniques:
    
    * **Learn the training recipe** — [Reasoning RL](reasoning-rl.md) explains how to build reasoning models with GRPO and verifiable rewards
    * **Compress into smaller models** — [Reasoning Distillation](reasoning-distillation.md) shows how to distill reasoning into 7B models
    * **Optimize inference** — [Inference Optimization](../inference-optimization/index.md) covers serving, batching, and KV-cache optimization
    * **Build agents** — [Agentic Systems](../agentic-systems/tool-use.md) extends reasoning to tool use and multi-step planning

## Knowledge Check

??? question "1. What is the key asymmetry that makes test-time compute scaling possible?"
    Verification is easier than generation. It's hard to solve a math problem, but easy to check if a solution is correct. This asymmetry enables generate-then-select strategies like best-of-N and tree search.

??? question "2. Why does self-consistency voting improve accuracy?"
    Correct answers are consistent across samples (the model arrives at the same correct answer via different reasoning paths), while errors are diverse (different samples make different mistakes). Majority voting amplifies the consistent signal and averages out the diverse noise.

??? question "3. What's the main advantage of a Process Reward Model (PRM) over an Outcome Reward Model (ORM)?"
    A PRM scores each reasoning step, enabling early pruning of incorrect reasoning branches and better credit assignment. An ORM only scores the final answer, so it can't distinguish between a lucky guess and a sound derivation. PRMs guide search more effectively but require step-level annotations.

??? question "4. When can self-correction make answers worse?"
    When there's no external verifier. The model's internal "critic" is the same model that made the error — it lacks reliable error detection. Studies show self-correction without external feedback often flips correct answers to incorrect ones. Always pair self-correction with a verifier (execution, proof checker, or trained PRM).

??? question "5. What is budget forcing and why is it needed?"
    Budget forcing constrains the number of thinking tokens — setting both minimum (to prevent premature answers on hard problems) and maximum (to prevent overthinking on easy problems). Without it, reasoning models waste compute on simple problems or fail to think hard enough on complex ones.

<div class="flashcard-deck" data-deck-id="test-time-compute" data-cards='[
  {"front": "What is test-time compute scaling?", "back": "Spending more computation during inference (more tokens, more samples, or search) can substitute for model size. Train a 7B model and let it think 10x longer instead of a 70B model."},
  {"front": "Why does self-consistency voting improve accuracy?", "back": "Correct answers are consistent across samples; errors are diverse. Majority voting amplifies the consistent signal and averages out the diverse noise."},
  {"front": "What is the advantage of a PRM over an ORM?", "back": "A PRM scores each reasoning step, enabling early pruning and better credit assignment. An ORM only scores the final answer, unable to distinguish lucky guesses."},
  {"front": "When can self-correction make answers worse?", "back": "Without an external verifier, the model&#39;s internal critic is the same model that made the error. Self-correction without external feedback often flips correct answers to incorrect."},
  {"front": "What is budget forcing in reasoning models?", "back": "Constraining the number of thinking tokens: minimum to prevent premature answers on hard problems, maximum to prevent overthinking on easy ones."},
  {"front": "What is the key asymmetry enabling test-time compute scaling?", "back": "Verification is easier than generation. It&#39;s hard to solve a math problem but easy to check if a solution is correct, enabling generate-then-select strategies."}
]'></div>

