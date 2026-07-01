# Prompting Techniques

## TL;DR

Prompting is how you communicate intent to an LLM without updating weights. The three foundational strategies — zero-shot, few-shot, and role prompting — form a spectrum from minimal to maximal context. Choosing the right one depends on task complexity, available examples, and the model's reasoning ability.

## Intuition

Think of prompting like giving instructions to a highly capable but literal-minded contractor. Zero-shot is like saying "paint my house" — works fine if the task is obvious. Few-shot is showing them three photos of houses you like first. Role prompting is saying "you are an award-winning architect" — it primes their entire frame of reference. Each technique gives the model more scaffolding, reducing ambiguity in what you actually want.

## How It Works

### Zero-Shot Prompting

Zero-shot provides only the task description with no examples. The model relies entirely on pre-trained knowledge.

```
Classify the sentiment of this review as positive or negative:
"The food was amazing but the service was terrible."
```

This works when the task aligns with patterns the model saw during pre-training. Modern instruction-tuned models (GPT-4, Claude, Gemini) are specifically trained to follow zero-shot instructions, making this the default starting point.

**When to use**: Simple classification, summarization, translation, or any task with a clear, well-known format.

### Few-Shot Prompting

Few-shot prepends $k$ input-output examples before the actual query. The model infers the task pattern from these demonstrations.

```
Classify the sentiment:

Review: "Loved every minute!" -> positive
Review: "Waste of time." -> negative
Review: "The food was amazing but the service was terrible." -> ?
```

The number of examples $k$ typically ranges from 2 to 8. More examples help with ambiguous or novel task formats, but consume context window and add latency. The quality and diversity of examples matters far more than quantity.

### Role Prompting

Role prompting assigns the model a persona or expertise domain via a system message or initial instruction.

```
You are a senior ML engineer at Google with 10 years of experience
in recommendation systems. Evaluate this architecture proposal...
```

This works because LLMs have seen millions of role-specific texts during pre-training (medical journals, legal documents, engineering docs). Assigning a role activates the corresponding distribution over vocabulary, reasoning style, and depth.

## Key Equations

Few-shot prompting is formally related to **in-context learning** (ICL). Given a prompt with examples $\{(x_1, y_1), \ldots, (x_k, y_k)\}$ and a query $x_{k+1}$, the model computes:

$$P(y_{k+1} \mid x_1, y_1, \ldots, x_k, y_k, x_{k+1})$$

This is conditioning on the entire context — no gradient updates occur. The model effectively performs implicit Bayesian inference over task hypotheses consistent with the demonstrations.

For zero-shot, this simplifies to:

$$P(y \mid \text{instruction}, x)$$

The "instruction" here is the natural language task description that replaces explicit examples.

## Code Implementation

```python
from openai import OpenAI

client = OpenAI()


def zero_shot(prompt: str, model: str = "gpt-4o") -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def few_shot(
    examples: list[tuple[str, str]],
    query: str,
    task_prefix: str = "",
    model: str = "gpt-4o",
) -> str:
    messages = []
    if task_prefix:
        messages.append({"role": "system", "content": task_prefix})
    for inp, out in examples:
        messages.append({"role": "user", "content": inp})
        messages.append({"role": "assistant", "content": out})
    messages.append({"role": "user", "content": query})
    response = client.chat.completions.create(model=model, messages=messages)
    return response.choices[0].message.content


def role_prompt(
    role: str,
    task: str,
    model: str = "gpt-4o",
) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": role},
            {"role": "user", "content": task},
        ],
    )
    return response.choices[0].message.content
```

## Interview Angle

Interviewers ask about prompting techniques to test whether you understand the LLM interface layer — the practical layer most engineers actually work with. Key points to hit:

- **Zero-shot is the baseline.** Always try it first. If it works, don't add complexity.
- **Few-shot trades context window for accuracy.** Each example costs tokens. Diminishing returns kick in fast — 3-5 examples usually capture the pattern.
- **Role prompting affects style more than accuracy.** It's powerful for domain-specific vocabulary and tone, but won't fix a fundamentally wrong approach.
- **Order and diversity of examples matter.** Placing the most similar example last (nearest-neighbor ordering) improves few-shot performance. Including edge cases helps more than adding redundant normal cases.

## Common Follow-Up Questions

**Q: How is few-shot different from fine-tuning?**
Few-shot changes the *prompt* (input); fine-tuning changes the *weights*. Few-shot is cheaper, faster, and doesn't require training infrastructure, but is limited by context length and doesn't truly teach the model new capabilities.

**Q: When does zero-shot fail?**
When the task format is unusual, the output schema is non-standard, or the task requires domain-specific reasoning the model wasn't explicitly trained on. Also fails for tasks with ambiguous instructions where examples would disambiguate.

**Q: Does the order of few-shot examples matter?**
Yes. Research shows that placing examples semantically similar to the query last improves performance. Recency bias in attention means the model weights the most recent examples more heavily.

**Q: Can role prompting cause hallucination?**
Yes — assigning a role like "you are a medical doctor" may cause the model to generate confident-sounding but fabricated medical advice. The role activates the *style* of authority without guaranteeing factual accuracy.

## Common Mistakes

- **Jumping to few-shot before trying zero-shot.** Instruction-tuned models are strong zero-shot performers. Adding examples wastes tokens if zero-shot already works.
- **Using too many examples.** 2-3 diverse examples outperform 10 similar ones. More examples also increase latency and cost.
- **Examples that are too similar.** If all examples are positive sentiment, the model may develop a bias. Include balanced, diverse demonstrations.
- **Confusing role prompting with system-level safety.** Setting "you are an expert" doesn't override safety training. The model still refuses harmful requests regardless of assigned role.
- **Ignoring prompt format sensitivity.** Small changes (newlines, capitalization, phrasing) can cause large output differences. Always test multiple formulations.

## Connections

- **Chain of Thought**: CoT is a prompting technique that can be applied within zero-shot or few-shot settings. It's the next step when standard prompting doesn't yield sufficient reasoning quality.
- **Few-Shot Prompting** (dedicated page): Deep dive into example selection strategies, formatting, and the theory of in-context learning.
- **Prompt Security**: All prompting techniques are vulnerable to injection attacks. Understanding the mechanics of prompting is prerequisite to understanding how attackers exploit it.
- **Fine-Tuning**: The alternative to prompting when you need persistent behavior changes. Fine-tuning replaces the need for long prompts but requires training data and compute.
- **Retrieval-Augmented Generation (RAG)**: RAG is essentially dynamic few-shot prompting where the "examples" are retrieved documents rather than hardcoded demonstrations.
