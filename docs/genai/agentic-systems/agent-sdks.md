---
title: "Agent SDKs"
tags:
  - agentic-systems
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Agent SDKs

## TL;DR

Agent SDKs provide the runtime scaffolding that turns an LLM into a functioning agent: tool registration and execution, memory management, multi-step orchestration, and safety guardrails. The landscape splits into three tiers: **low-level frameworks** (LangChain, LlamaIndex) that give maximum control with minimum abstraction, **high-level SDKs** (CrewAI, AutoGen, OpenAI Agents SDK) that provide opinionated agent patterns out of the box, and **protocol-level tools** (MCP SDK, A2A) that standardize inter-agent communication. Skills — reusable, composable capability modules — are the emerging abstraction layer that lets agents share and discover behaviors across frameworks. The choice of SDK determines your agent's architecture, extensibility, and production readiness more than any other decision.

**Interview key**: Know the framework landscape, understand when to use a low-level vs. high-level SDK, and be able to explain what skills bring to the table that raw tool calls don't.

???+ eli5 "🧸 Explain Like I'm 5"
    Agent SDKs are like Lego sets. A low-level SDK is a box of plain bricks — you can build anything, but you have to figure out the instructions yourself. A high-level SDK is a set with pre-built modules — a house roof, a car wheel — snap them together and you're done faster, but you're limited to what the kit includes. Skills are like a Lego-compatible brick from a different set — as long as it clicks in, it works with anything. You pick the set based on how custom your build needs to be.

---

## Intuition — The Construction Analogy

Building an agent without an SDK is like building a house without power tools. You can do it, but every nail is hammered by hand — tool registration, message formatting, retry logic, state management, each one custom.

Agent SDKs are the power tools. They handle the repetitive, error-prone parts:

- **Tool registration** → automatically formats tool schemas for each provider's API format
- **Execution loop** → manages the call → result → respond cycle with timeout and retry
- **Memory** → provides pluggable storage backends (in-memory, vector store, file)
- **Orchestration** → implements ReAct, plan-and-execute, or other agent patterns
- **Safety** → validates tool calls, sanitizes outputs, enforces rate limits

Skills take this further: they're pre-assembled sub-assemblies (like a pre-hung door frame). You don't build a search capability from scratch — you import a search skill that bundles the tool schema, execution logic, and error handling.

```mermaid
flowchart TB
    subgraph SDKLayer["SDK Abstraction Layers"]
        L1["Low-Level SDK<br/>(LangChain, LlamaIndex)"]
        L2["High-Level SDK<br/>(CrewAI, AutoGen)"]
        L3["Protocol SDK<br/>(MCP, A2A)"]
    end

    subgraph Skills["Skills Layer"]
        S1["Search Skill"]
        S2["Database Skill"]
        S3["Communication Skill"]
        S4["Analysis Skill"]
    end

    L1 --> Skills
    L2 --> Skills
    L3 --> Skills

    Skills --> Agent["Agent Application"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### Framework Comparison

| Dimension | Low-Level (LangChain) | High-Level (CrewAI) | Protocol (MCP SDK) |
|---|---|---|---|
| **Abstraction** | Minimal — you control the loop | Opinionated — agents as primitives | Protocol-focused — messages and transports |
| **Customization** | Maximum — every component replaceable | Limited — within the framework's patterns | Focused — protocol features only |
| **Learning curve** | Steep — understand chains, agents, tools | Moderate — agents and tasks | Moderate — protocol concepts |
| **Production readiness** | High — battle-tested, wide ecosystem | Medium — great for prototypes | High — designed for production |
| **Multi-agent** | Manual orchestration | Built-in (crew of agents) | A2A layer on top |
| **Memory** | Multiple backends | Built-in context | External (via resources) |
| **Best for** | Custom architectures, research | Rapid prototyping, standard patterns | Protocol-standard, multi-vendor |

### Low-Level SDK: LangChain

LangChain provides building blocks that you compose into an agent:

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate


@tool
def search_documents(query: str) -> str:
    """Search internal documents by keyword."""
    # Implementation
    return f"Results for: {query}"


llm = ChatOpenAI(model="gpt-4o-mini")
agent = create_react_agent(llm, [search_documents], PromptTemplate(...))
executor = AgentExecutor(agent=agent, tools=[search_documents])

result = executor.invoke({"input": "Find the deployment runbook"})
```

**Pros:** Maximum flexibility — you control the prompt, the parsing, the memory, the tool format.
**Cons:** You control everything — every customization requires understanding the internals.

### High-Level SDK: CrewAI

CrewAI provides opinionated agent, task, and crew primitives:

```python
from crewai import Agent, Task, Crew


researcher = Agent(
    role="Research Analyst",
    goal="Find relevant information",
    backstory="Expert researcher with access to internal tools",
    tools=[search_documents],
)

task = Task(
    description="Find the deployment runbook and summarize it",
    agent=researcher,
)

crew = Crew(agents=[researcher], tasks=[task])
result = crew.kickoff()
```

**Pros:** Fast to prototype — define agents and tasks, the framework handles the loop.
**Cons:** Constrained — hard to customize the execution flow or add non-standard behavior.

### Protocol SDK: MCP

MCP SDK focuses on protocol compliance and server development:

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("my-agent")

@mcp.tool()
def search_documents(query: str) -> str:
    """Search internal documents by keyword."""
    return f"Results for: {query}"

mcp.run(transport="stdio")
```

**Pros:** Protocol-standard — works with any MCP host. Focused on the interface, not the runtime.
**Cons:** No agent runtime — you need a host or build your own loop.

### Skills Architecture

Skills are the emerging abstraction for composable agent capabilities. A skill bundles:

1. **Tool definitions** — one or more tool schemas
2. **System prompt additions** — instructions for when to use the tools
3. **Validation logic** — input/output guards
4. **Metadata** — name, version, dependencies, cost estimate

```python
class Skill:
    """A composable agent capability module."""

    def __init__(
        self,
        name: str,
        version: str,
        tools: list[dict],
        prompt_additions: list[str],
        dependencies: list[str] | None = None,
    ):
        self.name = name
        self.version = version
        self.tools = tools
        self.prompt_additions = prompt_additions
        self.dependencies = dependencies or []

    def install(self, agent: "Agent") -> None:
        """Register tools and inject prompt additions into the agent."""
        for tool in self.tools:
            agent.register_tool(tool)
        for addition in self.prompt_additions:
            agent.add_system_prompt(addition)


# Pre-built skills
search_skill = Skill(
    name="document_search",
    version="1.0.0",
    tools=[search_documents_schema],
    prompt_additions=[
        "Use search_documents when the user asks about policies, "
        "runbooks, or documentation."
    ],
)

database_skill = Skill(
    name="database_access",
    version="2.1.0",
    tools=[query_database_schema, list_tables_schema],
    prompt_additions=[
        "Use query_database for SQL queries. Use list_tables to "
        "discover available tables."
    ],
    dependencies=["document_search"],
)
```

---

## Key Framework Selection Criteria

**Fit to problem vs. framework lock-in:**

$$R_{framework} = \frac{B_{fit}}{B_{fit} + L_{lockin}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    This is a simple score for picking an agent framework. B_fit is how well the framework's
    built-in patterns match your problem — high when the framework was designed for exactly
    your use case. L_lockin is how hard it will be to replace or customize the framework later.
    The ratio B_fit/(B_fit+L_lockin) ranges from 0 to 1. If a framework fits perfectly (B_fit=9)
    with modest lock-in (L_lockin=1), score = 0.9 — great choice. If fit is mediocre (B_fit=4)
    and you'll fight it constantly (L_lockin=6), score = 0.4 — probably not worth it.

Read this as: the return on choosing a framework is the benefit of its fit to your problem divided by the sum of fit benefits and lock-in costs. A framework that perfectly matches your use case with minimal customization is worth the lock-in. A framework you'll fight at every step isn't.

| Symbol | Meaning |
|---|---|
| $R_{framework}$ | Return on framework choice |
| $B_{fit}$ | Benefit from framework's built-in patterns matching your problem |
| $L_{lockin}$ | Cost of being unable to switch or customize |

**Mini-example:** Using CrewAI for a standard research agent: B_fit = 8 (perfect match), L_lockin = 2 (easy to replace). R = 8/10 = 0.8. Using LangChain for the same: B_fit = 6, L_lockin = 5. R = 6/11 = 0.55. CrewAI is the better choice despite the lock-in.

**Time-to-production with SDK:**

$$T = T_{build} + \frac{T_{fix}}{1 - A_{framework}}$$


Read this as: total time is build time plus fix time divided by one minus framework abstraction. Higher-abstraction frameworks (CrewAI) reduce build time but increase fix time when you hit framework limits.

| Symbol | Meaning |
|---|---|
| $T$ | Total time to production |
| $T_{build}$ | Initial development time |
| $T_{fix}$ | Time spent debugging and fixing issues |
| $A_{framework}$ | Framework abstraction level (0 to 1) |

???+ eli5 "🧸 Explain Like I'm 5"
    Picking an agent SDK is like choosing between a ready-made cake mix and baking from scratch. The mix (high-level SDK) gets you a cake fast — just add eggs and water. But if you want to change the flavor, you might have to start over. From scratch (low-level SDK) takes longer the first time, but you can change anything — different flour, less sugar, add chocolate chips. The right choice depends on whether the mix makes the cake you want.

---

## Code Implementation

### Custom Agent Runtime (Low-Level)

```python
import json
import time
from typing import Any, Callable

from openai import OpenAI


class Tool:
    """A registered tool with schema and executor."""

    def __init__(
        self,
        schema: dict[str, Any],
        executor: Callable[..., str],
    ):
        self.schema = schema
        self.executor = executor


class SimpleAgent:
    """Minimal agent runtime with ReAct-style loop."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_iterations: int = 10,
    ):
        self.client = OpenAI()
        self.model = model
        self.tools: dict[str, Tool] = {}
        self.max_iterations = max_iterations
        self.system_prompt = (
            "You are a helpful agent with access to tools. "
            "Use them when needed. Be concise."
        )

    def register_tool(
        self,
        name: str,
        schema: dict,
        executor: Callable,
    ):
        self.tools[name] = Tool(
            schema={"name": name, **schema}, executor=executor
        )

    def add_system_prompt(self, addition: str):
        self.system_prompt += f"\n{addition}"

    def run(self, user_input: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]

        tool_schemas = [
            t.schema for t in self.tools.values()
        ]

        for _ in range(self.max_iterations):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
                tool_choice="auto",
            )

            message = response.choices[0].message

            if not message.tool_calls:
                return message.content

            # Execute tool calls
            for tool_call in message.tool_calls:
                func = tool_call.function
                tool = self.tools.get(func.name)

                if not tool:
                    result = f"Error: unknown tool '{func.name}'"
                else:
                    try:
                        args = json.loads(func.arguments)
                        result = tool.executor(**args)
                    except Exception as e:
                        result = f"Error: {e}"

                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result),
                    }
                )

        return "Max iterations reached."


# Usage
def search_docs(query: str) -> str:
    return f"Found results for: {query}"


def get_weather(city: str) -> str:
    return f"Weather in {city}: 22°C, partly cloudy"


agent = SimpleAgent(model="gpt-4o-mini")
agent.register_tool(
    "search_documents",
    {
        "description": "Search documents by keyword",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                }
            },
            "required": ["query"],
        },
    },
    search_docs,
)
agent.register_tool(
    "get_weather",
    {
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name",
                }
            },
            "required": ["city"],
        },
    },
    get_weather,
)

print(
    agent.run("What's the weather in Tokyo and find docs about deployment")
)
```

### Skill Registry

```python
import json
from pathlib import Path
from typing import Any


class SkillRegistry:
    """Repository for discovering and installing agent skills."""

    def __init__(self, registry_path: str = "~/.agent-skills"):
        self.path = Path(registry_path).expanduser()
        self.path.mkdir(parents=True, exist_ok=True)

    def publish(self, name: str, version: str, skill: dict[str, Any]):
        """Publish a skill to the registry."""
        skill_path = self.path / name / version
        skill_path.mkdir(parents=True, exist_ok=True)

        with open(skill_path / "skill.json", "w") as f:
            json.dump(
                {
                    "name": name,
                    "version": version,
                    "tools": skill.get("tools", []),
                    "prompt_additions": skill.get(
                        "prompt_additions", []
                    ),
                    "dependencies": skill.get(
                        "dependencies", []
                    ),
                    "python_module": skill.get("python_module"),
                },
                f,
                indent=2,
            )

    def install(
        self, name: str, version: str | None = None
    ) -> dict[str, Any]:
        """Install a skill and return its configuration."""
        versions = sorted(
            (self.path / name).iterdir()
        ) if (self.path / name).exists() else []

        if not versions:
            raise ValueError(f"Skill '{name}' not found")

        target = versions[-1] if version is None else (
            self.path / name / version
        )

        with open(target / "skill.json") as f:
            return json.load(f)

    def search(self, query: str) -> list[dict]:
        """Search for skills by name or description."""
        results = []
        for skill_dir in self.path.iterdir():
            for version_dir in sorted(skill_dir.iterdir()):
                with open(version_dir / "skill.json") as f:
                    manifest = json.load(f)
                    if query.lower() in json.dumps(
                        manifest
                    ).lower():
                        results.append(manifest)
        return results


# Usage
registry = SkillRegistry()
registry.publish(
    "document-search",
    "1.0.0",
    {
        "tools": [
            {
                "name": "search_documents",
                "description": "Search by keyword",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    },
                    "required": ["query"],
                },
            }
        ],
        "prompt_additions": [
            "Use search_documents for document queries."
        ],
    },
)

skill = registry.install("document-search", "1.0.0")
print(f"Installed skill with {len(skill['tools'])} tools")
```

---

## Interview Angle

**Q1: Compare low-level (LangChain) and high-level (CrewAI) SDKs. When would you choose each?**

A: Low-level SDKs give you full control over the agent loop — you decide prompt construction, memory management, and orchestration. Choose them for custom architectures, research, or when you need non-standard behavior. High-level SDKs provide opinionated patterns — agents, tasks, crews — that get you to prototype faster. Choose them for standard use cases (research agents, content generation) where the framework's patterns match your needs.

**Q2: What are skills and why do they matter?**

A: Skills bundle tool definitions, prompt additions, validation logic, and metadata into reusable, composable modules. They matter because they solve the reuse problem — a search skill works in any agent framework that supports the skill interface, just like a library works in any programming language. Skills enable an ecosystem of pre-built capabilities that agents can discover and install dynamically.

**Q3: How does the MCP SDK differ from LangChain?**

A: The MCP SDK focuses on protocol compliance — it helps you build servers that expose tools, resources, and prompts over standardized transports. It doesn't provide an agent runtime (no execution loop, no memory, no orchestration). LangChain provides a full agent framework. They're complementary: build MCP servers with the MCP SDK, consume them with LangChain agents.

**Q4: What criteria should drive framework selection for a production agent system?**

A: Fit to problem (does the framework's patterns match your use case?), customization surface (can you override default behavior when needed?), ecosystem maturity (are there tools, integrations, and community support?), production features (observability, error handling, caching, rate limiting), and team expertise (can your team maintain it?).

**Q5: How do you handle multi-agent orchestration across different SDKs?**

A: Use protocol-level standards (MCP for tool access, A2A for agent communication) as the integration layer. Each agent can use a different SDK internally, but they communicate through standard protocols. The A2A protocol defines agent card discovery, task delegation, and result streaming — framework-agnostic.

**Q6: What happens when a high-level SDK doesn't support a pattern you need?**

A: Either drop down to the low-level API (most high-level SDKs expose internals), switch to a lower-level framework, or build the pattern yourself. The trade-off is time vs. flexibility. If you hit framework limits repeatedly, the SDK isn't the right fit — consider switching before you've invested too much.

**Q7: How do SDK choices affect production operations?**

A: Different SDKs have different observability support. LangChain has LangSmith for tracing. CrewAI has limited built-in observability. MCP servers can use any observability tool (OpenTelemetry). Consider your monitoring and debugging needs before choosing — a framework you can't debug in production is a liability.

---

## Common Mistakes

- **Choosing a framework for the wrong reason**: "Everyone uses LangChain" isn't a selection criteria. Evaluate against your use case. A simple research agent doesn't need LangChain's complexity; CrewAI or a custom 200-line runtime might be better.
- **Fighting the framework**: If you're overriding every default and monkey-patching internals, you chose the wrong framework. The SDK's abstraction should accelerate you, not slow you down.
- **No abstraction between SDK and application**: Hardcoding LangChain types throughout your application makes switching impossible. Abstract behind an agent interface so you can swap SDKs.
- **Ignoring skill interoperability**: Skills locked to a single framework can't be reused. Design skills with framework-agnostic tool schemas and prompt additions.
- **Over-engineering the agent runtime**: Many production agents run fine with 50 lines of orchestration code. An SDK with thousands of lines of dependencies isn't always better.
- **Underestimating the production gap**: A framework that works in a notebook may not work in production. Check for: structured logging, error recovery, rate limiting, caching, and deployment support before committing.

---

## Connections

- **[MCP Deep Dive](mcp-deep-dive.md)**: MCP SDK provides the protocol layer for tool discovery and invocation. Agent SDKs build on this protocol.
- **[Tool Schema Design](tool-schema-design.md)**: Skills bundle tool schemas. Well-designed schemas make skills more reliable and reusable.
- **[Agent Architectures](agent-architectures.md)**: The SDK implements the agent architecture (ReAct, plan-and-execute, etc.). The architecture page covers which patterns exist; the SDK page covers how to implement them.
- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: SDKs like CrewAI and AutoGen provide built-in multi-agent patterns. For cross-framework orchestration, use A2A protocol.
- **[Memory Architectures](memory-architectures.md)**: Most SDKs provide pluggable memory backends. Memory architecture choices determine which SDK features you can use.
- **[Agent Framework Comparison](agent-framework-comparison.md)**: Detailed comparison table of all major agent frameworks. Use this page when you need to decide between specific SDKs.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary difference between low-level and high-level agent SDKs?", "options": ["Low-level SDKs are faster; high-level SDKs are slower", "Low-level SDKs give maximum control with minimal abstraction; high-level SDKs provide opinionated patterns for faster prototyping", "Low-level SDKs only work with open-source models; high-level SDKs work with proprietary models", "Low-level SDKs don&#39;t support tools; high-level SDKs do"], "correct": 1, "explanation": "Low-level SDKs (LangChain, LlamaIndex) provide building blocks that you compose, giving maximum control but requiring deeper understanding. High-level SDKs (CrewAI, AutoGen) provide opinionated primitives (agents, tasks, crews) for faster prototyping but less customization. The right choice depends on how custom your agent architecture needs to be."}, {"question": "What is a skill in the context of agent development?", "options": ["A single tool definition", "A reusable, composable capability module bundling tool schemas, prompt additions, validation logic, and metadata", "A programming language for defining agent behavior", "A type of LLM fine-tuning"], "correct": 1, "explanation": "A skill bundles tool definitions, system prompt additions, validation logic, and metadata into a reusable module. Skills solve the reuse problem — a search skill works across frameworks if designed with framework-agnostic tool schemas. They enable agents to discover and install capabilities dynamically."}, {"question": "How does the MCP SDK relate to agent SDKs like LangChain?", "options": ["They are competitors — choose one or the other", "The MCP SDK focuses on protocol-level server development; agent SDKs like LangChain provide the runtime that consumes MCP servers", "LangChain replaces MCP entirely", "MCP SDK is built on top of LangChain"], "correct": 1, "explanation": "The MCP SDK focuses on building protocol-compliant servers that expose tools, resources, and prompts. It doesn&#39;t provide an agent runtime. Agent SDKs like LangChain provide the execution loop, memory, and orchestration that consume MCP servers. They are complementary layers in the stack."}, {"question": "What is a key warning sign that you&#39;ve chosen the wrong agent SDK?", "options": ["The framework has good documentation", "You are overriding every default behavior and monkey-patching internals", "The framework supports multiple model providers", "The framework has a large community"], "correct": 1, "explanation": "If you&#39;re fighting the framework by overriding defaults and monkey-patching internals, the SDK&#39;s abstraction doesn&#39;t match your use case. The right SDK should accelerate development, not create friction. Consider switching to a lower-level framework or a different high-level framework that better matches your patterns."}, {"question": "What should you consider before committing to a production agent SDK?", "options": ["Only the initial development speed", "Fit to problem, customization surface, ecosystem maturity, production features (observability, error handling), and team expertise", "The framework&#39;s GitHub star count", "Whether the framework supports streaming"], "correct": 1, "explanation": "Production readiness requires evaluating multiple dimensions: does the framework match your use case? Can you customize when needed? Does it have observability, error recovery, rate limiting, caching, and deployment support? Can your team maintain it? A framework that works in a notebook may not work in production — check the production gap before committing."}]'></div>

