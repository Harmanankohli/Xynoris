---
title: Tool Use & Function Calling
tags:
  - genai
  - agentic-systems
  - tool-use
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Tool Use & Function Calling

## Agent Architecture

```mermaid
flowchart LR
    User["User"] --> LLM["LLM Agent"]
    LLM --> Reason["Reason & Plan"]
    Reason --> Tool["Choose Tool"]
    Tool --> API["API Call"]
    Tool --> Code["Code Exec"]
    Tool --> Search["Web Search"]
    Tool --> DB["Database"]
    API --> Result["Observe Result"]
    Code --> Result
    Search --> Result
    DB --> Result
    Result --> LLM
    LLM --> User

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Tool use is the primitive every agentic system builds on — the bridge between language understanding and real-world action. Instead of generating answers from parametric knowledge alone, the model outputs structured function calls (name + arguments), the runtime executes them, and results feed back into the context. ReAct, multi-agent orchestration, and MCP all build on this foundation.

**Interview key**: Tool use is the foundation of every agentic system. Understand function calling deeply, and you understand the primitive that ReAct, multi-agent, and MCP all build on.

???+ eli5 "🧸 Explain Like I'm 5"
    A language model without tools only knows what it learned during training — it can't look things up or take actions. Tool use is like giving the model hands and a phone: it can now search the web, run code, query a database, and send messages. When it needs to use a tool, it says "call this function with these arguments," the computer runs it, and the result comes back into the conversation. This is the foundation of everything agentic.

---

## Intuition — The Skilled Librarian Analogy

Imagine a brilliant librarian who has read every book but cannot leave the desk. Without tools, they can only answer from memory — sometimes wrong, never current. Now give them a phone (API calls), a calculator (computation), and a filing cabinet (database queries). Suddenly they can look up real data, compute exact results, and retrieve documents on demand.

The LLM is the librarian's judgment — deciding *when* to use *which* tool and *how* to interpret the result. The tools are the librarian's hands. Function calling is the protocol between brain and hands.

---

## How It Works

### 1. Tool Registration

Tools are defined as JSON Schema objects describing the function name, description, and parameter types:

```json
{
  "name": "get_weather",
  "description": "Get current weather for a city",
  "parameters": {
    "type": "object",
    "properties": {
      "city": { "type": "string", "description": "City name" },
      "units": { "type": "string", "enum": ["celsius", "fahrenheit"] }
    },
    "required": ["city"]
  }
}
```

You inject these schemas into the system prompt or pass them as a separate `tools` parameter to the API.

### 2. Model Decision

During inference, the model can either:
- **Respond normally** — text generation
- **Call a tool** — output a structured JSON object with `name` and `arguments`

The model decides based on context. If you ask "What's 2+2?" it answers directly. If you ask "What's the weather in Tokyo?" it calls `get_weather({city: "Tokyo"})`.

### 3. Execution Loop

```text
User → LLM → [tool_call] → Runtime executes → [tool_result] → LLM → Final response
```

This is a **round-trip**. The runtime (not the model) executes the function. The model never sees raw API keys or executes code — it only describes what to call.

### 4. Structured Outputs

A related concept: forcing the model to respond in a specific JSON schema (not tool calling, but output formatting). Useful for extraction tasks, classification, and programmatic consumption.

```python
from pydantic import BaseModel

class SentimentResult(BaseModel):
    sentiment: str  # "positive" | "negative" | "neutral"
    confidence: float
    reasoning: str
```

Structured outputs use constrained decoding — the model's token probabilities are masked to only allow tokens that produce valid JSON matching the schema.

---

## Architecture

```mermaid
sequenceDiagram
    participant U as User
    participant LLM as LLM
    participant RT as Runtime
    participant DB as External Service

    U->>LLM: "What's the weather in Paris?"
    Note over LLM: Schema injected at init<br/>Model decides to call tool
    LLM->>RT: tool_call: get_weather({city:"Paris"})
    RT->>DB: HTTP GET /weather?city=Paris
    DB-->>RT: {temp: 18, condition: "cloudy"}
    RT-->>LLM: tool_result: {temp: 18, condition: "cloudy"}
    LLM->>U: "It's 18°C and cloudy in Paris."
```

```mermaid
sequenceDiagram
    participant U as User
    participant LLM as LLM
    participant RT as Runtime
    participant T1 as Tool A
    participant T2 as Tool B

    U->>LLM: Complex request
    LLM->>RT: tool_call: search(query)
    RT->>T1: Execute search
    T1-->>RT: Results
    RT-->>LLM: tool_result
    LLM->>RT: tool_call: compute(data)
    RT->>T2: Execute compute
    T2-->>RT: Computed value
    RT-->>LLM: tool_result
    LLM->>U: Final answer
```

```mermaid
flowchart LR
    A[User Message] --> B{LLM Decision}
    B -->|No tool needed| C[Text Response]
    B -->|Tool needed| D[Structured Tool Call]
    D --> E[Runtime Execution]
    E --> F[Tool Result]
    F --> G[LLM with Result]
    G --> H{More tools needed?}
    H -->|Yes| D
    H -->|No| C

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Code Implementation

### Basic Tool Use with OpenAI

```python
import json
import openai

# 1. Define tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get current stock price for a ticker symbol",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker, e.g. AAPL"
                    }
                },
                "required": ["ticker"]
            }
        }
    }
]

# 2. Simulated tool implementation
def get_stock_price(ticker: str) -> dict:
    prices = {"AAPL": 189.50, "GOOGL": 141.20, "MSFT": 378.90}
    return {"ticker": ticker, "price": prices.get(ticker, "Unknown")}

# 3. Execution loop
def chat_with_tools(user_message: str):
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        msg = response.choices[0].message

        # If no tool call, return the text response
        if not msg.tool_calls:
            return msg.content

        # Execute each tool call
        messages.append(msg)
        for tc in msg.tool_calls:
            fn = tc.function
            args = json.loads(fn.arguments)
            result = get_stock_price(**args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result)
            })

# Usage
print(chat_with_tools("What's AAPL trading at?"))
```

### Forced Structured Output

```python
from pydantic import BaseModel
from openai import OpenAI

class ExtractionResult(BaseModel):
    name: str
    email: str
    sentiment: str

client = OpenAI()
completion = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "Extract contact info and sentiment."},
        {"role": "user", "content": "Hi, I'm Jane (jane@example.com). I'm frustrated with the service."}
    ],
    response_format=ExtractionResult
)

result = completion.choices[0].message.parsed
# ExtractionResult(name="Jane", email="jane@example.com", sentiment="frustrated")
```

---

## Interview Angle

**Q: How does function calling work under the hood?**

A: The model is fine-tuned to output special tokens (e.g., `<tool_call>` ... `</tool_call>`) when it decides to invoke a tool. The JSON arguments are generated token-by-token with schema constraints. The runtime intercepts these tokens, executes the function, and feeds results back as a new message with role `tool`.

**Q: What's the difference between tool use and RAG?**

A: RAG retrieves documents and injects them as context — the model still generates the answer. Tool use delegates *computation* to an external function. RAG is for knowledge retrieval; tool use is for action execution. They're complementary.

**Q: How do you prevent hallucinated tool calls?**

A: Validate the function name against the registered tools list. Validate arguments against the JSON Schema. Use `strict: true` mode (OpenAI) to enforce schema compliance at the decoding level. Log and monitor for repeated invalid calls.

---

## Common Follow-Up Questions

1. **What happens when a tool call fails?**

   You pass the error back as the tool result. The model sees the error and can retry with different arguments or explain the failure to the user.

2. **Can the model call multiple tools in parallel?**

   Yes, most APIs support parallel tool calls in a single response (multiple `tool_calls` objects). The runtime executes them concurrently and returns all results.

3. **How do you handle tool calls that the model invents?**

   Validate against registered tool names. Reject unknown tools. Use system prompts to constrain when tools should be used.

4. **What about token costs with many tools?**

   Each tool definition consumes context window tokens. With 50+ tools, consider dynamic tool selection — use a lightweight classifier to pick relevant tools per query, or group tools into categories.

5. **Streaming and tool calls?**

   Tool calls are streamed as deltas. You accumulate the partial JSON, then execute once complete. Some libraries handle this automatically.

---

## Common Mistakes

- **Vague tool descriptions**: The model chooses tools based on descriptions. "Queries data" is useless; "Returns the last 30 days of stock prices for a given ticker symbol" is actionable.
- **No error handling in the loop**: If the tool throws, you must catch it and return an error message as the tool result. An unhandled exception crashes the conversation.
- **Trusting model-generated arguments blindly**: Always validate and sanitize. The model can generate SQL injection, invalid paths, or out-of-range values.
- **Too many tools**: More tools = more tokens in context + more decision surface. Start with 5-10 essential tools, expand only as needed.
- **Confusing structured outputs with tool calling**: Structured outputs constrain *response format*. Tool calling delegates *computation*. Different mechanisms, different use cases.

---

## Walkthrough

???+ example "Step 1: Tool Registration — Defining the Interface"
    Tools are defined as JSON Schema objects describing the function name, description, and parameter types. Each tool schema costs 200–500 tokens in the context window. The description is critical: the model chooses tools based on descriptions, so "queries data" is useless while "Returns the last 30 days of stock prices for a given ticker symbol" is actionable. Tool definitions are injected into the system prompt or passed as a separate `tools` parameter. Key schema elements: name (must be unique), description (model uses this to decide), parameters (JSON Schema with types, descriptions, and required fields), and optional strict mode for guaranteed schema compliance.

??? example "Step 2: Model Decision — When to Call a Tool"
    During inference, the model can either respond with text or output a structured tool call. The decision is made token-by-token: the model is fine-tuned to emit special tokens like `<tool_call>` when it decides to invoke a tool. The JSON arguments are generated token-by-token with schema constraints (constrained decoding). The model decides based on context — simple questions get direct answers, complex ones trigger tool calls. You can control this with `tool_choice`: "auto" (model decides), "required" (force a tool call), or "none" (disable tools). For structured extraction, use `tool_choice: required` with a single tool.

??? example "Step 3: Execution Loop — Round-Trip Protocol"
    The execution loop is a round-trip: User → LLM → [tool_call] → Runtime executes → [tool_result] → LLM → Final response. The runtime (not the model) executes the function with real API keys and network access. The model never sees raw secrets or executes code — it only describes what to call. If a tool call fails, pass the error back as the tool result; the model can retry with different arguments or apologize. Most APIs support parallel tool calls (multiple `tool_calls` in one response) — the runtime executes them concurrently and returns all results. Implement a max iteration limit (5–10) to prevent infinite loops.

??? example "Step 4: Structured Outputs — Constrained Decoding"
    Structured outputs force the model to respond in a specific JSON schema using constrained decoding — token probabilities are masked to only allow tokens that produce valid JSON matching the schema. This is different from tool calling: structured outputs constrain response format, while tool calling delegates computation. Use structured outputs for extraction tasks, classification, and any programmatic consumption. Pydantic models define the schema, and APIs like OpenAI's `response_format` parameter enforce it. Combine with tool calling: use tools for actions, structured outputs for parsing the final response.

??? example "Step 5: Production Patterns — Error Handling, Streaming, and Scale"
    Four key production patterns. **Error handling**: always validate function names against the registered list and arguments against schemas before execution. Catch exceptions and return error messages as tool results. **Streaming**: tool calls are streamed as deltas — accumulate partial JSON, then execute once complete. **Tool selection at scale**: with 50+ tools, the schema overhead (10K–25K tokens) consumes the context budget. Use dynamic tool selection — load only tools relevant to the current task phase (progressive disclosure) or group tools into categories. **Monitoring**: log every tool call, its arguments, result, and latency. Track tool-specific error rates and retry frequencies.

## Connections

- **ReAct pattern**: Tool use is the "Act" step in ReAct (Reason + Act). The model reasons about which tool to call, then acts by calling it.
- **Multi-agent systems**: Each agent in a multi-agent system has its own tool palette. Tool use is the primitive that gives agents capabilities.
- **MCP (Model Context Protocol)**: MCP is a standardized way to register and discover tools across systems. It's the protocol layer on top of tool use. For a deep dive into MCP as the standardized implementation of tool use, see [MCP Deep Dive](mcp-deep-dive.md).
- **RAG vs. Tool Use**: RAG can be implemented as a tool (`search_documents(query)`). Many agent systems treat retrieval as just another tool.
- **Structured outputs**: Constrained decoding that powers both structured responses and strict tool argument generation.
- **→ [Agent Safety & Guardrails](agent-safety-guardrails.md)**: Tool-level and action-level permissions, sandboxing, and prompt injection defense for tool-using agents.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the correct execution flow for LLM tool use?", "options": ["LLM generates text, runtime parses it for tool calls, executes them silently", "User calls the tool directly and passes results to the LLM", "LLM outputs a structured tool call, runtime executes it, and feeds the result back to the LLM for final response generation", "The LLM executes the tool internally using its own code interpreter"], "correct": 2, "explanation": "In tool use, the LLM outputs a structured function call (name + arguments), the runtime (not the model) executes it, and the result is fed back as a tool message. The model never sees raw API keys or executes code directly. This is a round-trip protocol between brain and hands."}, {"question": "How do you prevent the LLM from hallucinating tool calls to non-existent functions?", "options": ["Trust the model since it was fine-tuned for tool use", "Validate the function name against the registered tools list and validate arguments against the JSON Schema", "Add more tools to the system so the model has more options", "Use a lower temperature to prevent creative tool name generation"], "correct": 1, "explanation": "Always validate the function name against the registered tools list and validate arguments against the JSON Schema before execution. Use strict mode where available to enforce schema compliance at the decoding level. Log and monitor for repeated invalid calls as a safety measure."}, {"question": "What is the difference between tool use and RAG?", "options": ["They are identical - RAG is just a type of tool use", "RAG retrieves documents as context for the LLM to generate an answer; tool use delegates computation to an external function", "Tool use is always faster than RAG", "RAG requires structured output; tool use does not"], "correct": 1, "explanation": "RAG retrieves documents and injects them as context for the model to synthesize an answer. Tool use delegates computation or action execution to an external function. They are complementary: RAG for knowledge, tool use for action."}, {"question": "Why are clear tool descriptions critical for function calling?", "options": ["They improve performance by reducing JSON schema size", "The model chooses which tool to call based on the description - vague descriptions lead to incorrect tool selection", "They are required by the OpenAI API specification", "They reduce the number of tokens in the system prompt"], "correct": 1, "explanation": "The LLM decides which tool to call based on tool descriptions. A vague description like \"queries data\" leaves the model guessing when to use it. A specific description like \"Returns the last 30 days of stock prices for a given ticker\" makes the decision obvious. Tool descriptions are the most impactful lever for improving tool use reliability."}]'></div>

<div class="flashcard-deck" data-deck-id="tool-use" data-cards='[{"front": "What is the tool use execution flow?", "back": "LLM outputs structured function call, runtime executes, result feeds back as tool message for final response."}, {"front": "How to prevent hallucinated tool calls?", "back": "Validate function name against registered tools and arguments against JSON Schema."}, {"front": "Tool use vs. RAG?", "back": "RAG retrieves documents as context. Tool use delegates computation to external functions."}, {"front": "What happens on tool call failure?", "back": "Pass error back as tool result. Model can retry with different args or explain failure."}, {"front": "How to handle token costs with many tools?", "back": "Dynamic tool selection with lightweight classifier per query. Start with 5-10 tools."}, {"front": "Can models call multiple tools in parallel?", "back": "Yes. Most APIs support parallel tool_calls with concurrent execution."}]'></div>

