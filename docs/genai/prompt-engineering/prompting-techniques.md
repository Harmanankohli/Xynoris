---
title: Prompting Techniques
tags:
  - genai
  - prompt-engineering
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Prompting Techniques

## TL;DR

Every LLM interaction is a prompting problem — and choosing the right strategy is how you get useful output without fine-tuning. The three foundational strategies — zero-shot, few-shot, and role prompting — form a spectrum from minimal to maximal context. The choice depends on task complexity, available examples, and the model's reasoning ability.

## Intuition

Think of prompting like giving instructions to a highly capable but literal-minded contractor. Zero-shot is like saying "paint my house" — works fine if the task is obvious. Few-shot is showing them three photos of houses you like first. Role prompting is saying "you are an award-winning architect" — it primes their entire frame of reference. Each technique gives the model more scaffolding, reducing ambiguity in what you actually want.

=== "Zero-Shot"

    **Approach:** Task description only, no examples

    ```text
    Classify the sentiment of this review as positive or negative:
    "The food was amazing but the service was terrible."
    ```

    **When to use:** Default starting point — simple classification, summarization, translation, clear well-known formats
    **How it works:** Model relies on pre-trained knowledge. Instruction-tuned models (GPT-4, Claude, Gemini) learn to follow zero-shot instructions during training.
    **Trade-off:** Minimal tokens, no context wasted on examples

=== "Few-Shot"

    **Approach:** $k$ input-output examples before the query

    ```text
    Review: "Loved every minute!" -> positive
    Review: "Waste of time." -> negative
    Review: "The food was amazing but the service was terrible." -> ?
    ```

    **When to use:** Ambiguous or novel task formats, domain-specific tasks needing pattern demonstration
    **How it works:** Model infers task pattern from demonstrations. $k$ typically 2–8. Quality and diversity of examples matter more than quantity.
    **Trade-off:** Consumes context window, adds latency, diminishing returns after 3–5

=== "Role Prompting"

    **Approach:** Assign a persona or expertise domain

    ```text
    You are a senior ML engineer at Google with 10 years of experience
    in recommendation systems. Evaluate this architecture proposal...
    ```

    **When to use:** Domain-specific vocabulary, tone, or reasoning depth needed
    **How it works:** Activates distribution over vocabulary/reasoning style from pre-training (medical journals, legal docs, engineering texts)
    **Trade-off:** Affects style more than accuracy — won't fix fundamentally wrong approach

## Key Equations

Few-shot prompting implements **in-context learning** (ICL): given a prompt with examples $\{(x_1, y_1), \ldots, (x_k, y_k)\}$ and a query $x_{k+1}$, the model computes:

$$P(y_{k+1} \mid x_1, y_1, \ldots, x_k, y_k, x_{k+1})$$

This is conditioning on the entire context — no gradient updates occur. The model effectively performs implicit Bayesian inference over task hypotheses consistent with the demonstrations.

For zero-shot, this simplifies to:

$$P(y \mid \text{instruction}, x)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Few-shot ICL computes P(y_{k+1} | x₁,y₁,…,xₖ,yₖ,x_{k+1}) — the probability of the answer
    given the k examples plus the new question. The model reads the examples, infers the pattern
    (what kind of task this is, what format answers take), and uses that to predict y_{k+1}. No
    weights change — it all happens through attention over the context. Zero-shot simplifies to
    P(y | instruction, x): no examples, just a description of the task plus the input. The model
    relies entirely on what it learned during training to interpret "instruction" and produce y.
    More examples (few-shot) narrow the model's interpretation; zero-shot leaves more ambiguity.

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

Prompting techniques test whether you understand the LLM interface layer — the practical layer most engineers actually work with. Key points to hit:

- **Zero-shot is the baseline.** Always try it first. If it works, don't add complexity.
- **Few-shot trades context window for accuracy.** Each example costs tokens. Diminishing returns kick in fast — 3-5 examples usually capture the pattern.
- **Role prompting affects style more than accuracy.** It's powerful for domain-specific vocabulary and tone, but won't fix a fundamentally wrong approach.
- **Order and diversity of examples matter.** Placing the most similar example last (nearest-neighbor ordering) improves few-shot performance. Including edge cases helps more than adding redundant normal cases.

## Common Follow-Up Questions

**Q: How is few-shot different from fine-tuning?**
Few-shot changes the *prompt* (input); fine-tuning changes the *weights*. Few-shot is cheaper, faster, and doesn't require training infrastructure, but has a limited context window and doesn't truly teach the model new capabilities.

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
- **→ [Context Engineering](../context-engineering/index.md)**: When prompting alone isn't enough, context engineering provides systematic approaches to context budgeting, compaction, and agent harness design.
- **→ [Memory & State](../agentic-systems/memory-and-state.md)**: Agent memory extends prompting from stateless to stateful interactions, enabling long-running conversations and personalized behavior.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the recommended starting point when working with instruction-tuned LLMs?", "options": ["Always use few-shot with 10+ examples", "Start with zero-shot and add complexity only if needed", "Begin with role prompting for every task", "Use chain-of-thought from the first attempt"], "correct": 1, "explanation": "Instruction-tuned models like GPT-4 and Claude are specifically trained to follow zero-shot instructions well. Always try zero-shot first. Adding examples wastes tokens and adds latency if the model already handles the task correctly without them."}, {"question": "Why does the order of few-shot examples matter?", "options": ["The model processes examples randomly regardless of order", "Recency bias in attention means the model weights the most recent examples more heavily", "The first example sets the output format and cannot be changed", "Order only matters for classification tasks, not generation"], "correct": 1, "explanation": "Research shows that placing examples semantically similar to the actual query last improves performance. This is because recency bias in the attention mechanism causes the model to weight the most recent examples more heavily when inferring the task pattern."}, {"question": "Can role prompting cause hallucination?", "options": ["No, role prompting only affects the system prompt, not generation quality", "Yes, assigning an expert role activates authority style without guaranteeing factual accuracy", "No, role prompting always improves accuracy", "Only if the role is not a real profession"], "correct": 1, "explanation": "Assigning a role like \"you are a medical doctor\" activates the style and vocabulary of authority but does not guarantee factual accuracy. The model may generate confident-sounding but fabricated advice. Role prompting affects style more than accuracy."}, {"question": "How does few-shot prompting differ from fine-tuning?", "options": ["Few-shot changes the model weights; fine-tuning changes the prompt", "Few-shot changes the prompt (input context); fine-tuning changes the model weights", "They are identical in effect but differ in cost", "Few-shot requires labeled data; fine-tuning does not"], "correct": 1, "explanation": "Few-shot provides examples in the prompt at inference time without any gradient updates. Fine-tuning actually modifies the model weights through training. Few-shot is cheaper and faster but limited by context length and doesn&#39;t teach truly new capabilities."}, {"question": "What is the main risk of using too many few-shot examples?", "options": ["The model will overfit to the examples during inference", "It consumes context window, adds latency, and examples beyond 3-5 show diminishing returns", "The model will copy the examples verbatim instead of generalizing", "Few-shot examples beyond 3 are ignored by modern LLMs"], "correct": 1, "explanation": "More examples consume context window tokens and increase latency. Research consistently shows diminishing returns beyond 3-5 diverse examples. Quality and diversity of examples matter far more than quantity. Two diverse examples outperform ten similar ones."}]'></div>

<div class="flashcard-deck" data-deck-id="prompting-techniques" data-cards='[{"front": "What are the three foundational prompting strategies?", "back": "Zero-shot (task only), few-shot (k examples), and role prompting (persona assignment). They form a spectrum from minimal to maximal context."}, {"front": "What is the recommended starting point with instruction-tuned LLMs?", "back": "Always try zero-shot first. Models like GPT-4 and Claude are strong zero-shot performers. Add complexity only if needed."}, {"front": "Why does few-shot example order matter for performance?", "back": "Recency bias in attention means the model weights the most recent examples more. Place the most similar example last."}, {"front": "How does role prompting affect model behavior?", "back": "It activates domain-specific vocabulary and reasoning style but does not guarantee factual accuracy. Can increase hallucination risk."}, {"front": "What is the difference between few-shot and fine-tuning?", "back": "Few-shot changes the prompt (input); fine-tuning changes the weights. Few-shot is cheaper and faster but limited by context window."}, {"front": "What is the ideal number of few-shot examples?", "back": "2-5 diverse examples outperform 10+ similar ones. Quality and diversity matter far more than quantity."}]'></div>

