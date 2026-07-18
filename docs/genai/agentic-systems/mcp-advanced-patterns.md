---
title: "MCP Advanced Patterns"
tags:
  - mcp
  - agentic-systems
  - advanced
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# MCP Advanced Patterns

## TL;DR

Beyond basic tool calling, MCP provides four advanced primitives that enable sophisticated agent architectures: **resources** for URI-addressable data access with subscription-based live updates, **prompts** for reusable conversation templates with dynamic argument binding, **sampling** for server-initiated LLM completions that flip the client-server relationship, and **roots** for scoping server filesystem access. These features compose into patterns like resource-driven context construction, prompt-chained multi-step workflows, and sampling-based autonomous server agents. Async task support (progress notifications, cancellation) keeps long-running operations manageable. The key insight is that these aren't separate features — they're complementary mechanisms that together give MCP the expressiveness of a full protocol rather than just a function-calling spec.

**Interview key**: Advanced MCP is about the interplay between primitives. Know how resources feed prompts, how sampling enables server-side autonomy, and how roots constrain the security boundary.

???+ eli5 "🧸 Explain Like I'm 5"
    MCP has four superpowers beyond just calling tools. Resources are like a library card — you can read any book (data) by its call number (URI). Prompts are like Mad Libs — fill in the blanks and you get a complete story. Sampling is like borrowing your friend's brain for a second to solve a hard problem. Roots are like setting a rule that says "you can only play in the backyard, not the whole house."

---

## Intuition — The Workshop Analogy

Imagine a fully equipped workshop where an agent builds solutions. The core MCP primitives map to different parts of the workshop:

- **Tools** are the power tools — you pick one up, use it, and put it down. They do things.
- **Resources** are the reference library — schematics, datasheets, material specs. You read them to understand what you're working with.
- **Prompts** are the instruction templates — "To assemble a model X widget, follow these steps: ____." Fill in the blanks, get a procedure.
- **Sampling** is calling over the senior engineer from across the room — "Hey, can you look at this circuit and tell me what's wrong?" You borrow their brain.
- **Roots** are the "do not cross" lines painted on the floor — "You can use the workbench and parts bins, but don't go into the chemical storage room."

The advanced patterns come from combining these primitives: read a resource (datasheet), use it to fill a prompt template (assembly instructions), call a tool (solder the joint), and use sampling (ask the senior engineer to inspect the result).

```mermaid
flowchart TB
    subgraph Primitives["MCP Primitives"]
        T["🔧 Tools<br/>Invoke actions"]
        R["📚 Resources<br/>Read data by URI"]
        P["📝 Prompts<br/>Template with args"]
        S["🧠 Sampling<br/>Server requests LLM"]
        Root["📁 Roots<br/>Filesystem scope"]
    end

    subgraph Patterns["Composition Patterns"]
        P1["Resource → Prompt<br/>Read data, fill template"]
        P2["Tool + Sampling<br/>Execute, then analyze result"]
        P3["Prompt Chain<br/>Multi-step workflow"]
        P4["Resource Subscription<br/>Live data feed"]
    end

    Primitives --> Patterns
    Patterns --> App["Sophisticated Agent Behavior"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### Resources — URI-Addressable Data

Resources expose data that the LLM can read. Unlike tools (which the LLM decides to call), the host typically reads resources to provide context before or during conversation.

**Resource structure:**

```json
{
  "uri": "doc://kb/architecture",
  "name": "System Architecture Document",
  "description": "Describes the microservices architecture",
  "mimeType": "text/markdown",
  "size": 24580
}
```

**Resource templates** use RFC 6570 URI Templates for parameterized access:

```json
{
  "uriTemplate": "doc://kb/{category}/{doc_id}",
  "name": "Knowledge Base Document",
  "description": "Access documents by category and ID",
  "mimeType": "text/markdown"
}
```

**Resource subscriptions** enable live data feeds:

```mermaid
sequenceDiagram
    participant C as MCP Client
    participant S as MCP Server

    C->>S: resources/subscribe (uri: "doc://kb/live-updates")
    S-->>C: OK
    Note over C,S: Subscribe to changes

    S->>C: notifications/resources/updated
    Note over C: Resource changed
    C->>S: resources/read (uri: "doc://kb/live-updates")
    S-->>C: Updated content

    S->>C: notifications/resources/updated
    C->>S: resources/read
    S-->>C: Updated content
```

**When to use resources vs. tools:**

| Scenario | Resource | Tool |
|---|---|---|
| Fetch static data | ✅ Read resource | ❌ |
| Execute a computation | ❌ | ✅ Call tool |
| Stream live updates | ✅ Subscribe + read | ❌ |
| Modify state | ❌ | ✅ Call tool |
| Large data payload | ✅ Paginated read | ❌ (content-limited) |

### Prompts — Reusable Conversation Templates

Prompts are templates that the host can present to the user or inject into the LLM conversation. They support argument schemas for dynamic content.

**Prompt structure with arguments:**

```json
{
  "name": "code_review_prompt",
  "description": "Review code changes for a pull request",
  "arguments": [
    {
      "name": "language",
      "description": "Programming language",
      "required": true
    },
    {
      "name": "code",
      "description": "Code snippet to review",
      "required": true
    },
    {
      "name": "severity",
      "description": "Review depth: quick|standard|deep",
      "required": false
    }
  ]
}
```

**Prompt result (multi-message conversation):**

```json
{
  "messages": [
    {
      "role": "system",
      "content": {
        "type": "text",
        "text": "You are reviewing code in {{language}}. Look for bugs, security issues, and style problems."
      }
    },
    {
      "role": "user",
      "content": {
        "type": "text",
        "text": "Review the following {{language}} code and provide {{severity}}-level analysis:\n\n{{code}}"
      }
    }
  ]
}
```

**Prompt chains:** A prompt can reference another prompt. The host resolves the chain recursively, building a multi-step conversation:

```mermaid
flowchart LR
    P1["Step 1: analyze_prompt"] --> P2["Step 2: research_prompt"]
    P2 --> P3["Step 3: summarize_prompt"]
    P3 --> Result["Final conversation"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Sampling — Server-Initiated LLM Completions

Sampling reverses the usual flow: the server asks the client to use its LLM to generate text. This enables servers to make autonomous decisions without hosting their own model.

**Sampling request:**

```json
{
  "method": "sampling/createMessage",
  "params": {
    "messages": [
      {
        "role": "user",
        "content": {
          "type": "text",
          "text": "Summarize the database schema differences between staging and production."
        }
      }
    ],
    "modelPreferences": {
      "hints": [{ "name": "claude-sonnet-4" }],
      "costPriority": 0.3,
      "speedPriority": 0.5,
      "intelligencePriority": 0.2
    },
    "maxTokens": 500
  }
}
```

**Model preferences** let the server express priorities without hardcoding a model name:

`costPriority`, `speedPriority`, `intelligencePriority` — values between 0 and 1 that sum to 1. The client uses these to select the optimal model.

**Security considerations for sampling:**

| Concern | Mitigation |
|---|---|
| **Cost abuse** | Rate-limit sampling per server; set daily budgets |
| **Content policy violations** | Pre-screen sampling requests with content filters |
| **Data exfiltration** | Inspect sampling messages for sensitive data patterns |
| **Runaway generation** | Enforce `maxTokens` limits; implement timeout |
| **Consent** | Gate all sampling requests behind user approval |

### Roots — Filesystem Scoping

Roots tell the server which filesystem paths or URIs are in scope. Think of them as a trust boundary for file operations.

```json
{
  "roots": [
    {
      "uri": "file:///home/user/projects/myapp",
      "name": "Main Project Directory"
    },
    {
      "uri": "file:///home/user/data/reference",
      "name": "Reference Data"
    }
  ]
}
```

**How servers use roots:**
- A filesystem server refuses to serve files outside declared roots
- A database server maps roots to allowed database connections
- A deployment server restricts operations to roots that match project paths

**Important:** Roots are a trust boundary, not a hard security mechanism. The server should still validate all paths. A compromised server can ignore roots entirely.

### Async Tasks and Progress Notifications

Long-running operations use progress notifications to keep the client informed:

```text
Server → Client:
{"jsonrpc":"2.0","method":"notifications/progress","params":{"progressToken":"abc123","progress":0.3,"total":1.0,"message":"Querying database...}}

Server → Client:
{"jsonrpc":"2.0","method":"notifications/progress","params":{"progressToken":"abc123","progress":0.6,"total":1.0,"message":"Processing results..."}}

Server → Client:
{"jsonrpc":"2.0","method":"notifications/progress","params":{"progressToken":"abc123","progress":1.0,"total":1.0,"message":"Complete"}}
```

The client sends `progressToken` when invoking a tool, and the server uses it in progress notifications.

---

## Key Advanced Patterns

### Pattern 1: Resource-Driven Context Construction

The host reads resources before the LLM conversation starts, building a rich context window:

```mermaid
flowchart LR
    Init["Host initializes"] --> ReadKB["Read resource: kb/project-overview"]
    ReadKB --> ReadSchema["Read resource: db/schema/latest"]
    ReadSchema --> ReadConfig["Read resource: config/production"]
    ReadConfig --> StartConv["Start LLM conversation<br/>with context"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

This is equivalent to RAG for MCP — the resources replace document retrieval with structured, URI-addressable data access.

### Pattern 2: Sampling-Based Autonomous Server

A server uses sampling to make autonomous decisions without waiting for the LLM:

```mermaid
sequenceDiagram
    participant C as MCP Client
    participant S as MCP Server

    Note over S: Server receives tool call
    S->>C: sampling/createMessage
    Note over C: Client generates text
    C-->>S: Completion
    Note over S: Server interprets result
    S->>S: Makes autonomous decision
    S->>C: Tool result
```

Use cases: a database server that decides which indexes to create based on query patterns; a deployment server that chooses rollback strategies based on error analysis.

### Pattern 3: Prompt Chain Workflows

Multiple prompts composed into a multi-step workflow:

```text
Step 1: "analyze_code" prompt → System analyzes the code
Step 2: "generate_tests" prompt → System generates test cases
Step 3: "review_tests" prompt → System reviews its own output
```

The host manages the chain, passing intermediate results as arguments to subsequent prompts.

---

## Code Implementation

### Resource Server with Subscriptions

```python
import time
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("live-monitor")

# In-memory metrics store
METRICS: dict[str, float] = {
    "cpu_usage": 45.2,
    "memory_usage": 62.1,
    "requests_per_second": 1200,
}


@mcp.resource("monitor://metrics/{metric_name}")
def get_metric(metric_name: str) -> str:
    """Retrieve a specific system metric value."""
    if metric_name not in METRICS:
        raise ValueError(f"Unknown metric: {metric_name}")
    return f"{metric_name}: {METRICS[metric_name]}"


@mcp.resource("monitor://metrics")
def list_metrics() -> str:
    """List all available system metrics."""
    return "\n".join(f"{k}: {v}" for k, v in METRICS.items())


@mcp.tool()
def update_metric(name: str, value: float) -> str:
    """Update a system metric value and notify subscribers."""
    METRICS[name] = value
    return f"Metric '{name}' updated to {value}"


@mcp.tool()
def simulate_work(duration: float) -> str:
    """Simulate a long-running operation with progress."""
    steps = 5
    for i in range(steps):
        time.sleep(duration / steps)
        # Progress notification is sent automatically by the framework
        # when the tool yields progress
        yield f"Step {i + 1}/{steps} complete"
    return f"Work completed in {duration}s"


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### Prompt Server with Dynamic Templates

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("prompt-templates")


@mcp.prompt()
def analyze_logs(
    service: str,
    time_range: str = "last_hour",
    severity: str = "error",
) -> str:
    """Generate a prompt for log analysis."""
    return (
        f"Analyze the {service} logs from {time_range}.\n"
        f"Focus on {severity}-level messages.\n"
        f"Identify patterns, root causes, and recommended actions."
    )


@mcp.prompt()
def generate_api_docs(endpoint: str, method: str = "GET") -> list[dict]:
    """Generate multiple messages for API documentation."""
    return [
        {
            "role": "system",
            "content": {
                "type": "text",
                "text": "You are an API documentation specialist.",
            },
        },
        {
            "role": "user",
            "content": {
                "type": "text",
                "text": (
                    f"Generate comprehensive documentation for "
                    f"{method} {endpoint}.\n"
                    f"Include: description, parameters, request example, "
                    f"response example, and error codes."
                ),
            },
        },
    ]


@mcp.prompt()
def incident_response(
    severity: str,
    service: str,
    symptoms: str,
) -> str:
    """Template for incident response escalation."""
    return (
        f"Incident severity: {severity}\n"
        f"Affected service: {service}\n"
        f"Symptoms: {symptoms}\n\n"
        f"Generate an incident response plan including:\n"
        f"1. Immediate mitigation steps\n"
        f"2. Root cause investigation approach\n"
        f"3. Communication template for stakeholders\n"
        f"4. Post-mortem questions"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### Sampling-Enabled Server

```python
from mcp.server.fastmcp import FastMCP
from mcp.types import SamplingMessage, TextContent

mcp = FastMCP("intelligent-router")


@mcp.tool()
async def classify_request(text: str, categories: list[str]) -> str:
    """Use the host's LLM to classify a request into categories."""
    result = await mcp.session.create_message(
        messages=[
            SamplingMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text=(
                        f"Classify the following request into one of "
                        f"these categories: {', '.join(categories)}\n\n"
                        f"Request: {text}\n\n"
                        f"Respond with only the category name."
                    ),
                ),
            )
        ],
        max_tokens=50,
    )
    return result.content.text


@mcp.tool()
async def generate_summary(data: str, max_length: int = 200) -> str:
    """Use the host's LLM to summarize data."""
    result = await mcp.session.create_message(
        messages=[
            SamplingMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text=(
                        f"Summarize the following in at most "
                        f"{max_length} characters:\n\n{data}"
                    ),
                ),
            )
        ],
        max_tokens=100,
    )
    return result.content.text


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### Client-Side Resource Subscription

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def monitor_metrics():
    server_params = StdioServerParameters(
        command="python", args=["live_monitor_server.py"]
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Subscribe to metric changes
            await session.subscribe_resource("monitor://metrics/cpu_usage")

            async for notification in session.incoming_notifications:
                if notification.method == "notifications/resources/updated":
                    resource = await session.read_resource(
                        "monitor://metrics/cpu_usage"
                    )
                    print(f"CPU usage updated: {resource.contents[0].text}")

                    # Break after first update for demo
                    break

            await session.unsubscribe_resource("monitor://metrics/cpu_usage")


asyncio.run(monitor_metrics())
```

---

## Interview Angle

**Q1: How are resources different from tools in MCP?**

A: Resources are data sources accessed by URI — the host reads them to provide context to the LLM. Tools are invocable actions — the LLM calls them to perform computation or modify state. Resources are "read this," tools are "do this." Resources support subscriptions for live updates; tools support progress notifications. They're complementary: read a resource to get data, then call a tool to act on it.

**Q2: What's the use case for sampling? When would a server need to call the LLM?**

A: Sampling enables servers to make autonomous decisions. A database server might use sampling to decide which indexes to create based on query patterns. A deployment server might use sampling to analyze error logs and choose a rollback strategy. The server avoids hosting its own LLM — it borrows the host's. Use sampling when the server needs intelligence but doesn't need its own model.

**Q3: How do roots contribute to security?**

A: Roots define the filesystem scope the server can access — `file:///home/user/project` limits the server to that directory. They're a trust boundary, not a hard security enforcement (a compromised server can ignore them). Use roots to implement the principle of least privilege: give the server only the paths it needs.

**Q4: How would you implement a multi-step workflow using prompts?**

A: Create a chain of prompts where each step's output feeds as input to the next. The host orchestrates: call `prompts/get` for step 1, execute the conversation, extract the result, pass it as an argument to step 2's prompt, repeat. Prompt arguments can reference values populated by earlier steps. This turns static templates into dynamic workflows.

**Q5: What happens when a resource the LLM needs doesn't exist?**

A: The server returns an error for `resources/read`. The host should handle this gracefully — either fail the conversation or ask the LLM to try a different resource. Resources can be discovered via `resources/list` and `resources/templates/list`, so the LLM should check availability before attempting to read.

**Q6: How do progress notifications work for long-running tool calls?**

A: The client sends a `progressToken` when making the tool call. The server sends `notifications/progress` with the token, a progress value (0.0 to 1.0), and an optional message. The client can display a progress bar and cancel the operation if needed. Progress is optional — servers that don't support it just return the result when ready.

**Q7: Can a server use sampling recursively — call the LLM, get a result, then make another sampling request based on that result?**

A: Technically yes, but it's dangerous — you lose control over costs and content. The host can rate-limit sampling requests, set `maxTokens` limits, and require user consent for each request. Recursive sampling is an anti-pattern; if the server needs complex reasoning, it should return an intermediate result and let the host's LLM drive the next step.

---

## Common Mistakes

- **Treating resources as tools**: Resources are for reading data, tools are for actions. Don't use `resources/read` to trigger side effects, and don't use `tools/call` just to fetch data.
- **No subscription cleanup**: Every `resources/subscribe` should have a matching `resources/unsubscribe`. Orphan subscriptions waste server resources.
- **Overloading prompt arguments**: Templates with 15+ arguments are hard to use and produce unpredictable results. Keep prompts focused—3-5 arguments max.
- **Ignoring model preferences in sampling**: Without `modelPreferences`, the client picks a default model. For tasks that need speed (simple classification) vs. intelligence (complex analysis), set appropriate priorities.
- **Sampling without consent gating**: Sampling costs money and can generate harmful content. Always gate behind user consent, rate limits, and content filters.
- **Overly broad roots**: `file:///` as a root gives the server access to the entire filesystem. Scope roots to the minimum necessary directories.
- **Assuming resources are cached**: Resources are read fresh each time unless the server explicitly supports caching. For expensive reads, use subscriptions to detect changes rather than polling.

---

## Connections

- **[MCP Deep Dive](mcp-deep-dive.md)**: The core protocol page. Covers tools, resources, and prompts at the introductory level. This page adds the depth on composition and advanced patterns.
- **[MCP Security](mcp-security.md)**: Sampling and roots introduce security considerations. Sampling can be abused for cost and content issues; roots provide a trust boundary but aren't hard enforcement.
- **[MCP Transports](mcp-transports.md)**: Progress notifications and subscriptions work over all transports, but the latency characteristics differ. stdio gives the best experience for high-frequency resource updates.
- **[Tool Schema Design](tool-schema-design.md)**: Tools that use sampling still need well-designed schemas. The schema design patterns apply to all tools, regardless of internal implementation.
- **[Memory Architectures](memory-architectures.md)**: Resources are MCP's mechanism for providing context — closely related to memory architectures that manage what the LLM can reference.
- **[Structured Output](../production-patterns/structured-output.md)**: Prompt templates often produce structured outputs. Combined with resource data, they enable robust context construction pipelines.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary difference between MCP resources and MCP tools?", "options": ["Resources are faster than tools", "Resources read data by URI; tools invoke actions", "Tools are only available over HTTP; resources work with all transports", "Resources require authentication; tools do not"], "correct": 1, "explanation": "Resources expose data that the host reads by URI — they&#39;re for providing context. Tools are invocable actions the LLM calls — they&#39;re for performing work. Resources support subscriptions for live updates; tools support progress notifications for long-running operations."}, {"question": "What does MCP sampling enable?", "options": ["The client to sample random documents from resources", "The server to request the client&#39;s LLM to generate text, enabling autonomous decisions without the server hosting its own model", "A method for A/B testing different prompt templates", "Rate-limited tool execution during peak hours"], "correct": 1, "explanation": "Sampling flips the client-server relationship: the server sends a sampling/createMessage request asking the client to run its LLM. This lets servers make intelligent decisions (classification, summarization, analysis) without hosting their own model. The host retains control through rate limits, consent gating, and content filtering."}, {"question": "What is the purpose of MCP roots?", "options": ["Roots define the database connection string the server should use", "Roots declare which filesystem paths or URIs are in scope for the server, creating a trust boundary", "Roots establish the root URI for prompt discovery", "Roots set the logging level for the server"], "correct": 1, "explanation": "Roots tell the server which filesystem paths or URIs are in scope. They implement the principle of least privilege — a filesystem server should refuse to serve files outside declared roots. They are a trust boundary, not a hard security mechanism; a compromised server can still ignore them."}, {"question": "How do progress notifications work for long-running tool calls?", "options": ["The server sends polling requests to the client", "The client sends a progressToken with the tool call, and the server sends notifications/progress messages with that token", "Progress is not supported in MCP — tools must return within 5 seconds", "The client estimates progress based on elapsed time"], "correct": 1, "explanation": "The client includes a progressToken when invoking a tool. The server sends notifications/progress messages containing this token, a progress value (0.0 to 1.0), and an optional message. The client can display a progress bar and cancel the operation if needed. Progress is optional."}, {"question": "What should modelPreferences in a sampling request include?", "options": ["The exact model name to use", "Priority values for cost, speed, and intelligence (summing to 1) plus optional model hints", "A list of disallowed models", "The temperature, top-k, and top-p parameters"], "correct": 1, "explanation": "ModelPreferences contain costPriority, speedPriority, and intelligencePriority — values between 0 and 1 that sum to 1. The client uses these to select the optimal model. Optional hints suggest specific model families. The server doesn&#39;t hardcode a model name, letting the client choose based on availability and cost."}]'></div>
