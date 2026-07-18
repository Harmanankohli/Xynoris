---
title: "Structured Output & Constrained Decoding"
tags: ["genai", "production", "structured-output", "json-mode", "constrained-decoding", "function-calling"]
last_reviewed: 2026-07
---

# Structured Output & Constrained Decoding

## TL;DR

Structured output forces LLMs to return machine-parseable responses instead of free-form text. Two approaches exist: **prompt-level** (ask nicely, retry) and **decoding-level** (mask invalid tokens). In production, always prefer decoding-level guarantees. JSON mode guarantees valid JSON; constrained decoding guarantees valid JSON matching a specific schema.

---

## Intuition — The Form Analogy

Imagine asking someone to fill out a tax form versus asking them to "describe their finances." The form constrains what they can write — numbers in number fields, dates in date fields. Free-form text is expressive but unreliable for downstream processing. Structured output is the form: it trades expressiveness for reliability.

In production, every LLM response feeds into code — a database insert, an API call, a UI render. Free text means regex parsing, brittle string splitting, and silent failures. Structured output means `json.parse()` and typed objects.

---

=== "Prompt-Level"

    **Approach:** Tell the model to respond in JSON, parse the output

    ```python
    system_prompt = """Respond with valid JSON matching this schema:
    {"name": str, "age": int, "sentiment": "positive"|"negative"|"neutral"}"""
    ```

    **Guarantees:** None — models add markdown fences, trailing commas, commentary, or hallucinate fields
    **Best for:** Quick prototyping, non-critical tasks
    **Limitation:** Requires retry logic and validation

=== "JSON Mode"

    **Approach:** Provider-native `response_format` parameter

    | Provider | Method | Guarantees |
    |----------|--------|------------|
    | OpenAI | `response_format: {type: "json_object"}` | Valid JSON, no schema |
    | Anthropic | Prompt-based (no native mode) | None — must use tool calling |
    | Google | `response_mime_type: "application/json"` | Valid JSON + optional schema |

    **⚠ JSON mode ≠ schema compliance.** The model can return `{"foo": 1}` when you expected `{"name": "Alice", "age": 30}`.

=== "Structured Outputs"

    **Approach:** OpenAI `response_format` with JSON Schema (constrained decoding)

    ```python
    from pydantic import BaseModel
    from openai import OpenAI

    class UserInfo(BaseModel):
        name: str
        age: int
        sentiment: str

    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Extract: Alice is 30 and happy"}],
        response_format=UserInfo
    )
    result = completion.choices[0].message.parsed
    ```

    **Guarantees:** Schema compliance, correct types, enum constraints
    **Best for:** Production systems needing reliable structured output

=== "When to Choose"

    **Function Calling** — Structured output with a side effect. Model outputs a tool call, runtime executes it. Identical output format to structured outputs. Some teams use tool calling purely for formatting.

    **Constrained Decoding (Grammar-Guided)** — The gold standard for local models. FSM masks logits at inference time so only valid tokens are allowed. Guarantees schema compliance without retries.

    **Libraries:**

    | Library | Approach | Backend |
    |---------|----------|---------|
    | Instructor | Patch OpenAI, Pydantic models | OpenAI Structured Outputs |
    | Outlines | Constrained decoding via FSM | vLLM, transformers |
    | LMQL | Query language with constraints | Multiple backends |
    | Guidance | Template-based constraints | Local + API models |

    | Scenario | Recommended |
    |----------|------------|
    | Quick prototype | Prompt-level |
    | Production, OpenAI | Structured Outputs |
    | Production, local model | Outlines (constrained decoding) |
    | Multi-provider | Instructor |

**Constrained decoding probability** — at each step $t$, the model computes logits $\mathbf{z}_t$ over vocabulary $V$. The grammar defines a set of valid tokens $V_t^{\text{valid}} \subseteq V$:

$$P(w_t \mid w_{<t}, \text{schema}) = \frac{\exp(z_{w_t})}{\sum_{w \in V_t^{\text{valid}}} \exp(z_w)} \quad \text{for } w_t \in V_t^{\text{valid}}$$

Tokens outside $V_t^{\text{valid}}$ get probability 0. This is a **conditional distribution** — the model's preferences are preserved among valid tokens only.

**Retry probability** — without constrained decoding, the probability of valid output after $n$ retries:

$$P(\text{valid after } n) = 1 - (1 - p)^n$$

???+ eli5 "🧸 Explain Like I'm 5"
    Constrained decoding works by masking the softmax denominator: only sum over valid tokens
    V_valid, so invalid tokens get probability zero without even appearing in the distribution.
    The model's preferences among valid tokens are preserved — it still prefers the most likely
    valid continuation. The retry probability formula is simpler: if each attempt independently
    succeeds with probability p, then (1-p)^n is the chance ALL n attempts fail, and 1 minus
    that is the chance at least one succeeds. At p=0.7, n=3 gives 1-(0.3)³=1-0.027=97%. The
    lesson: constrained decoding gives 100% valid output on the first try; unconstrained needs
    retries even at high single-shot success rates.

where $p$ is the single-shot validity rate. If $p = 0.7$, you need 3 retries for 97% success.

---

## Code Implementation

### Instructor with Pydantic (Production Pattern)

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel, field_validator
from enum import Enum

class Sentiment(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral = "neutral"

class Extraction(BaseModel):
    name: str
    age: int
    sentiment: Sentiment

    @field_validator("age")
    @classmethod
    def validate_age(cls, v):
        if not 0 <= v <= 150:
            raise ValueError("Age must be 0-150")
        return v

client = instructor.from_openai(OpenAI())

result = client.chat.completions.create(
    model="gpt-4o",
    response_model=Extraction,
    max_retries=3,
    messages=[
        {"role": "user", "content": "Alice is 30 and seems happy"}
    ]
)
# Extraction(name="Alice", age=30, sentiment=Sentiment.positive)
```

### Outlines with Local Models

```python
import outlines
from pydantic import BaseModel

class Character(BaseModel):
    name: str
    age: int
    species: str

model = outlines.models.transformers("mistralai/Mistral-7B-v0.1")
generator = outlines.generate.json(model, Character)

result = generator("Generate a fantasy character: ")
# Character(name="Gandalf", age=2000, species="Maia")
```

### Anthropic Workaround (Tool Calling as Structured Output)

```python
import anthropic
from pydantic import BaseModel

class Output(BaseModel):
    answer: str
    confidence: float

client = anthropic.Anthropic()
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=[{
        "name": "format_output",
        "description": "Format the response",
        "input_schema": Output.model_json_schema()
    }],
    tool_choice={"type": "tool", "name": "format_output"},
    messages=[{"role": "user", "content": "What is 2+2?"}]
)
result = Output(**response.content[0].input)
```

---

## Interview Angle

**Q: What's the difference between JSON mode and constrained decoding?**

A: JSON mode guarantees the output is valid JSON. Constrained decoding guarantees the output is valid JSON *matching a specific schema*. JSON mode can return `{}` when you expected a `User` object. Constrained decoding uses a finite-state machine to mask logits at each token, so only schema-compliant tokens are possible. No retries needed.

**Q: When would you use function calling for structured output instead of response_format?**

A: When the provider doesn't support `response_format` with a schema (e.g., Anthropic), or when you want the model to have the *option* of calling a tool versus responding normally. Function calling is a superset — structured output is a special case where you always force the tool call.

**Q: What are the tradeoffs of constrained decoding?**

A: Pros: guaranteed validity, no retries, lower latency. Cons: requires access to model logits (can't use with some API providers), grammar compilation overhead, can reduce output quality if the schema is overly restrictive (the model's preferred tokens may be masked).

**Q: How do you handle streaming with structured output?**

A: You accumulate the streamed JSON chunks and parse once complete. With constrained decoding, each partial stream is a valid prefix of a valid JSON object. Libraries like Instructor handle this automatically.

---

## Common Follow-Up Questions

1. **Does constrained decoding hurt output quality?**

   Slightly. Masking logits forces the model to choose suboptimal tokens when its preferred token is invalid. For well-designed schemas, the effect is minimal. For overly restrictive schemas (deeply nested, many required fields), quality can degrade noticeably.

2. **How do you handle nested objects and arrays?**

   JSON Schema supports `items`, `properties`, and `additionalProperties`. Constrained decoding handles these via pushdown automata (not just finite-state machines) because JSON has nested structure requiring a stack.

3. **What about enum constraints?**

   Both OpenAI Structured Outlines and Outlines enforce enum values at the token level. The model literally cannot generate a value outside the enum. This is one of the strongest guarantees.

4. **Can you use Zod instead of Pydantic?**

   Yes, for TypeScript. Libraries like `zod-to-json-schema` convert Zod schemas to JSON Schema. The Vercel AI SDK uses this pattern natively.

5. **What if the model can't fill the schema?**

   Add optional fields, default values, or "unknown" enum values. A rigid schema that rejects valid inputs is worse than a flexible one that accepts some noise.

---

## Common Mistakes

- **Trusting JSON mode to be schema-compliant**: JSON mode guarantees valid JSON, not your schema. Use Structured Outputs or constrained decoding for schema guarantees.
- **Over-constraining schemas**: Deeply nested required schemas force the model into awkward token sequences. Keep schemas flat when possible. Allow optional fields.
- **No retry logic for prompt-level JSON**: If you're just asking for JSON in the prompt (no native support), you need exponential backoff with retry. Expect 20-30% failure rate on first attempt.
- **Ignoring provider differences**: OpenAI, Anthropic, and Google have different structured output APIs. Abstract them behind a common interface (Instructor does this).
- **Forgetting Pydantic validators**: Constrained decoding ensures JSON structure, not semantic validity. `age: int` allows `-5`. Add Pydantic validators for semantic constraints.
- **Streaming before parsing**: Don't try to parse partial JSON from a stream. Accumulate, then parse. Constrained decoding ensures the final parse succeeds.

---

## Connections

- **Tool Use / Function Calling**: Structured output and function calling share the same underlying mechanism — schema-constrained token generation. Function calling adds execution semantics. MCP's tool definitions use JSON Schema for structured tool arguments — see [MCP Deep Dive](../agentic-systems/mcp-deep-dive.md).
- **Streaming Architecture**: Streaming structured output requires accumulating partial JSON. Constrained decoding ensures each partial stream is a valid prefix.
- **Inference Optimization**: Constrained decoding adds overhead (grammar compilation, logit masking). Trade off latency for reliability.
- **Evaluation**: Measuring structured output quality requires parsing success rates and schema compliance metrics, not just BLEU/ROUGE.
- **Guardrails & Safety**: Output schemas act as a soft guardrail — they constrain what the model can say. Combine with content filtering for defense in depth.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between JSON mode and constrained decoding?", "options": ["JSON mode is faster; constrained decoding is more accurate", "JSON mode guarantees valid JSON output; constrained decoding guarantees valid JSON matching a specific schema", "They are identical features with different names across providers", "Constrained decoding only works with local models, not APIs"], "correct": 1, "explanation": "JSON mode (e.g., OpenAI&#39;s response_format json_object) guarantees the output parses as valid JSON but does not enforce any schema. Constrained decoding uses a finite-state machine to mask token logits at each step, ensuring the output is valid JSON that exactly matches your specified schema."}, {"question": "How does constrained decoding enforce schema compliance at the token level?", "options": ["It validates the full JSON output after generation and retries on failure", "It masks the model&#39;s output logits so only tokens that produce schema-compliant JSON are allowed at each decoding step", "It trains a separate model to post-process the output into the correct schema", "It uses regex to parse and correct the output during streaming"], "correct": 1, "explanation": "Constrained decoding converts the JSON Schema into a context-free grammar and pushdown automaton. At each decoding step, it computes which tokens are valid given the current parse state and masks invalid tokens by setting their logits to negative infinity. This guarantees schema compliance without retries."}, {"question": "When would you use function calling purely for structured output formatting rather than actual tool execution?", "options": ["Never, function calling is only for tool execution", "When the provider lacks native structured output support (e.g., Anthropic) or when you want optional tool invocation", "Only for simple string outputs", "When you need streaming support"], "correct": 1, "explanation": "Some providers like Anthropic lack native schema-constrained response_format. Function calling with a forced tool choice achieves the same effect by requiring the model to output arguments matching your schema. The model calls a \"format_output\" tool, and you read the arguments as your structured data."}, {"question": "What is the main tradeoff of constrained decoding?", "options": ["It is much slower than prompt-level approaches", "It requires access to model logits (not available via all API providers) and can reduce quality if schemas are overly restrictive", "It only works with integer and string types, not nested objects", "It increases latency by 10x compared to JSON mode"], "correct": 1, "explanation": "Constrained decoding requires access to raw model logits, which not all API providers expose. Additionally, overly restrictive schemas can force the model into suboptimal token sequences, slightly reducing output quality. For well-designed, flat schemas, the quality impact is minimal."}, {"question": "Why should you add Pydantic validators even when using constrained decoding?", "options": ["Constrained decoding and Pydantic validators do the same thing, so it is redundant", "Constrained decoding ensures JSON structure but not semantic validity - it allows age=-5 if the schema says age is an integer", "Pydantic validators are required for the decoding FSM to work", "Validators improve the model&#39;s output quality during generation"], "correct": 1, "explanation": "Constrained decoding guarantees structural compliance: correct JSON syntax, required fields present, correct types. But it cannot enforce semantic constraints like age being between 0 and 150. Pydantic field validators catch these semantic violations after parsing, providing defense in depth."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="structured-output" data-cards='[{"front": "What are the two approaches to structured output?", "back": "Prompt-level where you ask the model to return JSON and retry on failures, and decoding-level where invalid tokens are masked at generation time using a finite-state machine."}, {"front": "What is the difference between JSON mode and constrained decoding?", "back": "JSON mode guarantees the output is valid JSON but does not enforce any schema. Constrained decoding guarantees the output is valid JSON matching a specific schema by masking logits so only schema-compliant tokens are possible."}, {"front": "What is constrained decoding probability?", "back": "At each token step, the grammar defines a set of valid tokens. Invalid tokens get probability zero, and the model's preferences are preserved among valid tokens only. No retries are needed."}, {"front": "When would you use function calling for structured output?", "back": "When the provider lacks native structured output support like Anthropic, or when you want the model to have the option of calling a tool versus responding normally."}, {"front": "What are the tradeoffs of constrained decoding?", "back": "Pros: guaranteed validity with no retries and lower latency. Cons: requires access to model logits unavailable with some API providers, grammar compilation overhead, and potential output quality reduction with overly restrictive schemas."}, {"front": "How do you handle streaming with structured output?", "back": "Accumulate the streamed JSON chunks and parse once the stream completes. With constrained decoding, each partial stream is a valid prefix of a valid JSON object, but you still defer parsing until the final chunk."}, {"front": "What is the retry probability formula for prompt-level JSON?", "back": "P(valid after n) = 1 minus (1 minus p) to the n, where p is the single-shot validity rate. If p equals 0.7, you need 3 retries for 97 percent success rate."}, {"front": "What are the three production structured output approaches by provider?", "back": "OpenAI offers Structured Outputs with response_format and Pydantic schema. Anthropic uses tool calling as a workaround. Google offers response_mime_type with optional JSON Schema. Abstract them behind Instructor for multi-provider setups."}, {"front": "Why add Pydantic validators on top of constrained decoding?", "back": "Constrained decoding ensures JSON structural validity but not semantic validity. An age field of type int allows negative 5. Pydantic field validators catch these semantic violations after parsing."}, {"front": "What is a common mistake with JSON mode?", "back": "Trusting JSON mode to be schema-compliant. JSON mode guarantees valid JSON syntax but not that the output matches your expected shape. The model can return an empty object when you expect a User object with specific fields."}]'></div>
