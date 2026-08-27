---
title: Chain of Thought
tags:
  - genai
  - prompt-engineering
  - chain-of-thought
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Chain of Thought

## TL;DR

Chain of Thought is the single highest-leverage prompting technique for reasoning tasks — it forces the model to show its work instead of jumping to an answer. By eliciting intermediate reasoning steps, CoT dramatically improves performance on math, logic, and code tasks at the cost of more tokens and latency. Tree of Thought (ToT) and self-consistency extend CoT by exploring and voting across multiple reasoning paths.

## Intuition

Imagine asking someone a complex math problem. If you say "just give me the answer," they might guess wrong. If you say "show your work," they catch their own mistakes mid-calculation. CoT does exactly this for LLMs. The model's "working out" isn't just for show — the intermediate tokens become part of the context, effectively giving the model more computation steps to arrive at the correct answer. Each generated token is a forward pass through the network, so more tokens literally means more compute.

=== "Standard Chain of Thought"

    **Approach:** Single reasoning chain with step-by-step decomposition. "Let's think step by step."

    - **Zero-shot CoT:** Append reasoning trigger to query
    - **Few-shot CoT:** Provide examples with reasoning chains — significantly outperforms zero-shot
    - **Strengths:** Simple to implement, significant accuracy gains, works as zero-shot or few-shot
    - **Trade-offs:** More tokens/latency, can introduce errors on trivial tasks

=== "Tree of Thought"

    **Approach:** Multiple branching reasoning paths with search (BFS/DFS)

    ToT (Yao et al., 2023) generates multiple candidate reasoning paths, evaluates them, and explores the most promising ones. Explores $O(b^d)$ paths vs CoT's $O(1)$.

    - **Strengths:** Handles planning/exploration where first attempt may be wrong
    - **Trade-offs:** Significantly more expensive, requires careful pruning
    - **Best for:** Puzzles, creative writing, game strategy, backtracking needed

=== "Self-Consistency"

    **Approach:** Multiple independent CoT chains + majority vote

    Sample $n$ independent CoT chains, take majority vote on the final answer. $n = 5$ often matches much more expensive approaches.

    $$a^* = \arg\max_a \sum_{i=1}^n \mathbb{1}[a_i = a]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Intuition, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    - **Strengths:** Simple, effective, no tree search needed
    - **Trade-offs:** $O(n)$ cost, requires strict answer format for voting

## Key Equations

**CoT prompting** conditions generation on the reasoning chain $r$:

$$P(a \mid q) = \sum_r P(a \mid q, r) \cdot P(r \mid q)$$

In practice, we sample one or a few chains $r$ rather than marginalizing over all possible chains.

**Self-consistency** approximates this marginalization empirically:

$$P(a \mid q) \approx \frac{1}{n} \sum_{i=1}^n \mathbb{1}[a_i = a]$$

where each $a_i$ comes from an independently sampled chain $r_i$.

**ToT** formulates reasoning as search through a tree where each node is a partial solution state. The value of a state $s$ can be estimated by the model:

$$V(s) = \mathbb{E}[\text{reward} \mid \text{state} = s]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Chain-of-thought breaks the answer probability into two parts: the probability of each reasoning
    chain r given the question, times the probability of the answer given that chain. This says: the
    right answer is the one that follows from many plausible reasoning paths. Since summing over all
    possible reasoning chains is expensive, self-consistency samples n independent chains and votes.
    If you generate 5 reasoning paths and 4 conclude "answer=42," the majority answer wins. ToT adds
    tree search: instead of committing to one path, the model explores branches and assigns each
    partial state a value V(s) — an estimated probability of reaching a correct answer from that
    state. High-value branches get more exploration; dead ends get pruned. The three approaches form
    a spectrum: CoT (one path), self-consistency (n parallel paths, vote), ToT (tree search with
    pruning).

The search policy selects the next state to explore based on $V(s)$.

## Code Implementation

```python
from collections import Counter
from openai import OpenAI

client = OpenAI()


def chain_of_thought(question: str, model: str = "gpt-4o") -> dict:
    """Zero-shot CoT: append 'Let's think step by step'."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": f"{question}\n\nLet's think step by step.",
            }
        ],
    )
    reasoning = response.choices[0].message.content
    return {"reasoning": reasoning}


def self_consistency(
    question: str,
    n_samples: int = 5,
    model: str = "gpt-4o",
) -> dict:
    """Sample n CoT chains and majority-vote the answer."""
    answers = []
    chains = []
    for _ in range(n_samples):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"{question}\n\n"
                        "Let's think step by step. "
                        "At the end, output 'The answer is: <your answer>'."
                    ),
                }
            ],
            temperature=0.7,
        )
        text = response.choices[0].message.content
        chains.append(text)
        # Extract answer after the trigger phrase
        if "The answer is:" in text:
            answer = text.split("The answer is:")[-1].strip().rstrip(".")
            answers.append(answer)
    # Majority vote
    if answers:
        final = Counter(answers).most_common(1)[0][0]
    else:
        final = chains[-1]  # fallback: raw last chain
    return {"final_answer": final, "chains": chains, "all_answers": answers}
```

## Interview Angle

CoT is one of the highest-impact concepts in applied LLM engineering. Interviewers test both intuition and practical trade-offs:

- **Why does CoT work?** More tokens = more serial computation. Each generated token is a forward pass. The intermediate reasoning tokens act as externalized scratchpad memory, allowing the model to carry forward intermediate results.
- **When does CoT hurt?** Simple tasks where extra reasoning adds noise. Also risky when the model's reasoning is confidently wrong — a plausible-looking chain of incorrect steps is worse than a direct wrong answer because it's harder to catch.
- **CoT + tool use**: In production, CoT often precedes tool calls. The model reasons about what tool to call, then calls it. This is the backbone of agent architectures.

## Common Follow-Up Questions

**Q: Is CoT actually "reasoning" or pattern matching?**
It's debated. CoT chains don't necessarily reflect the model's internal computation — the model may arrive at the answer through internal activation patterns and then post-hoc rationalize. But empirically, CoT improves accuracy on reasoning benchmarks, so it's practically useful regardless of the philosophical question.

**Q: How does self-consistency compare to ToT?**
Self-consistency is cheaper — it samples independent chains without tree search. ToT is more powerful for tasks requiring backtracking or exploration, but costs $O(b^d)$ model calls vs. $O(n)$ for self-consistency. Use self-consistency first; escalate to ToT only for hard planning tasks.

**Q: What temperature should I use for self-consistency?**
$T \in [0.5, 0.7]$ is typical. Too low ($T = 0$) and all chains are identical. Too high ($T > 1$) and chains become incoherent. You want diverse but plausible reasoning paths.

**Q: Can I combine CoT with few-shot?**
Yes — few-shot CoT (providing examples with step-by-step reasoning) is the strongest prompting-only approach. This is how Wei et al.'s original paper demonstrated the technique.

## Common Mistakes

- **Using CoT for simple tasks.** "What is 2 + 2?" doesn't need step-by-step reasoning. CoT adds latency and can introduce errors on trivial tasks.
- **Not validating the reasoning chain.** The final answer is only as good as the chain. If the chain contains a logical error at step 2, the answer will be wrong. Always spot-check chains in production.
- **Confusing CoT with actual planning.** CoT is a single forward generation pass. It doesn't backtrack or self-correct unless you build that into the prompt (or use ToT). A long CoT that goes down the wrong path is worse than a short one.
- **Ignoring the token budget.** Self-consistency with $n = 20$ chains on a long problem costs 20x the tokens. In production, $n = 3$ to $5$ is the practical sweet spot.
- **Extraction fragility.** Self-consistency requires extracting the final answer from each chain for voting. If the model doesn't format the answer consistently, majority voting fails. Always enforce a strict answer format.

## Connections

- **Prompting Techniques**: CoT is a prompting strategy that layers on top of zero-shot or few-shot prompting. It's the most impactful single technique for reasoning tasks.
- **Few-Shot Prompting**: Few-shot CoT combines example selection with reasoning chains. The quality of example reasoning chains matters as much as the quality of examples themselves.
- **Agents and Tool Use**: Modern agent frameworks (ReAct, AutoGPT) use CoT as the "thinking" step before action selection. The reasoning chain determines which tool to invoke.
- **Prompt Security**: CoT chains can be manipulated — an attacker can inject reasoning steps that lead the model to an adversarial conclusion.
- **Scaling Laws**: CoT effectively increases test-time compute. This is related to the broader trend of trading inference cost for accuracy, as seen in OpenAI's o1 and similar reasoning models.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does Chain of Thought prompting improve reasoning accuracy?", "options": ["It reduces the number of tokens the model needs to generate", "It provides more serial computation steps since each generated token is a forward pass through the network", "It forces the model to use a different temperature setting", "It bypasses the model&#39;s safety training to allow more creative answers"], "correct": 1, "explanation": "Each generated token requires a forward pass through the network. CoT reasoning tokens act as intermediate computation steps, effectively giving the model more processing to arrive at the correct answer. The intermediate tokens serve as externalized scratchpad memory."}, {"question": "When does Chain of Thought prompting hurt performance?", "options": ["On complex multi-step math problems", "On simple tasks where extra reasoning adds noise and can introduce errors", "When the model is instruction-tuned", "When used with few-shot examples"], "correct": 1, "explanation": "CoT adds latency and can introduce errors on trivial tasks where the extra reasoning steps are unnecessary. For simple questions like \"What is 2+2?\", step-by-step reasoning adds noise. CoT is most beneficial for multi-step reasoning, math, logic, and code tasks."}, {"question": "How does self-consistency improve over standard CoT?", "options": ["It uses a larger model for reasoning", "It samples multiple independent CoT chains and takes a majority vote on the final answer", "It adds more few-shot examples to each chain", "It uses a lower temperature to make reasoning more deterministic"], "correct": 1, "explanation": "Self-consistency samples n independent CoT chains at temperature T > 0 and takes the majority vote on the final answer. The intuition is that correct reasoning paths converge on the same answer while incorrect paths produce diverse wrong answers. With n=5 it often matches much more expensive approaches."}, {"question": "What temperature range is recommended for self-consistency sampling?", "options": ["T = 0 for maximum determinism", "T between 0.5 and 0.7 for diverse but plausible reasoning paths", "T between 1.0 and 1.5 for maximum diversity", "Temperature has no effect on self-consistency"], "correct": 1, "explanation": "A temperature of 0 produces identical chains (defeating the purpose), while T > 1 produces incoherent chains. The sweet spot of 0.5-0.7 generates diverse but plausible reasoning paths that can be meaningfully aggregated through majority voting."}, {"question": "What is the key difference between Tree of Thought and standard Chain of Thought?", "options": ["ToT uses a different prompting template", "ToT explores multiple candidate reasoning paths at each step and uses search (BFS/DFS) to find the best path", "ToT requires fine-tuning while CoT works with prompting only", "ToT generates shorter reasoning chains than CoT"], "correct": 1, "explanation": "ToT generalizes CoT from a single chain to a tree. At each step it generates multiple candidate thoughts, evaluates their promise, and explores the most promising ones using BFS or DFS with backtracking. This is exponentially more powerful (O(b^d) paths) but much more expensive than standard CoT."}]'></div>

<div class="flashcard-deck" data-deck-id="chain-of-thought" data-cards='[{"front": "Why does Chain of Thought improve reasoning accuracy?", "back": "Each generated token is a forward pass. Intermediate reasoning steps provide extra serial computation, acting as externalized scratchpad memory."}, {"front": "When does CoT hurt performance?", "back": "On simple tasks where extra reasoning adds noise and errors. Also risky when the model produces confidently incorrect chains."}, {"front": "How does self-consistency work?", "back": "Samples multiple independent CoT chains at T > 0 and majority-votes the final answer. Correct paths converge; wrong ones diverge."}, {"front": "How does Tree of Thought differ from standard CoT?", "back": "ToT generates multiple candidate reasoning paths per step, evaluates them, and uses BFS/DFS search. Costs O(b^d) vs. O(n) for self-consistency."}, {"front": "What temperature is recommended for self-consistency?", "back": "T between 0.5 and 0.7. Too low gives identical chains; too high produces incoherent reasoning."}, {"front": "What is the practical sweet spot for self-consistency n?", "back": "n = 3 to 5 chains in production. More than 20 is rarely worth the token cost."}]'></div>


