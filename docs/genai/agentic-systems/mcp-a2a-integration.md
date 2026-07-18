---
title: "MCP + A2A Integration Patterns"
tags:
  - genai
  - agentic-systems
  - mcp
  - a2a
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# MCP + A2A Integration Patterns

## TL;DR

MCP and A2A aren't competing standards — they solve different problems at different layers. MCP connects agents to tools (internal wiring); A2A connects agents to agents (inter-city highways). Together they form the interoperability foundation for enterprise agent platforms.

**Interview key:** Think of MCP as the internal road system (each building connects to power, water, internet) and A2A as the highway system connecting cities. You need both.

???+ eli5 "🧸 Explain Like I'm 5"
    MCP is the wiring inside a building (connecting a model to its tools — databases, APIs, files). A2A is the road between buildings (connecting one agent to another agent). A city needs both: indoor plumbing and outdoor roads. MCP + A2A together let you build agents that use their own tools AND delegate subtasks to other specialized agents, all through standardized protocols.

---

## Intuition — The City Analogy

A company's agent ecosystem is like a collection of cities:

- **MCP is the internal infrastructure** — roads, power lines, water pipes. Each building (agent) connects to its utilities (tools) via standardized interfaces. A database tool, a search engine, a code runner — all connected through the same protocol.
- **A2A is the highway system** — connecting cities to each other. Agents in different teams, departments, or organizations discover each other, delegate tasks, and exchange results via a standard protocol.

You wouldn't use highways to connect a building to its power grid (use MCP). You wouldn't use internal plumbing to connect two cities (use A2A). The right tool for the right layer.

---

## How It Works

### The Agent Interoperability Stack

```mermaid
graph TB
    subgraph "Layer 4: Inter-Agent Communication"
        A2A[A2A Protocol<br/>Agent-to-Agent]
    end

    subgraph "Layer 3: Orchestration"
        FW[Agent Framework<br/>LangGraph · CrewAI · Custom]
    end

    subgraph "Layer 2: Agent-to-Tool Communication"
        MCP[MCP Protocol<br/>Agent-to-Tool]
    end

    subgraph "Layer 1: Reasoning"
        LLM[LLM<br/>Reasoning Engine]
    end

    A2A --> FW
    FW --> MCP
    MCP --> LLM

    style A2A fill:#e1f5fe
    style MCP fill:#e8f5e9
    style FW fill:#fff3e0
    style LLM fill:#fce4ec

linkStyle default stroke:#888,stroke-width:1.5px;
```

Each layer has a clear responsibility:

| Layer | Protocol | Connects | Key Primitive |
|-------|----------|----------|---------------|
| 4. Inter-Agent | A2A | Agent ↔ Agent | Task (lifecycle-managed unit of work) |
| 3. Orchestration | Framework | Logic ↔ Logic | Graph / Chain / Crew |
| 2. Agent-to-Tool | MCP | Agent ↔ Tool | Tool (JSON Schema function) |
| 1. Reasoning | None | Agent ↔ LLM | Prompt + Completion |

### Integration Patterns

There are four primary patterns for composing MCP and A2A. Each serves a different architectural need.

#### Pattern 1 — Gateway Agent

A single agent exposes capabilities externally via A2A and uses MCP internally for tool access. External agents delegate tasks via A2A; the gateway fulfills them using its MCP tool connections.

```mermaid
graph LR
    subgraph "External Agents"
        EA1[Research Agent]
        EA2[Code Agent]
    end

    subgraph "Gateway Agent"
        A2A_S[A2A Server]
        LOGIC[Agent Logic]
        MCP_C1[MCP Client]
        MCP_C2[MCP Client]
    end

    subgraph "MCP Servers"
        DB[(Database)]
        API[External API]
    end

    EA1 -->|A2A| A2A_S
    EA2 -->|A2A| A2A_S
    A2A_S --> LOGIC
    LOGIC --> MCP_C1
    LOGIC --> MCP_C2
    MCP_C1 -->|MCP| DB
    MCP_C2 -->|MCP| API

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use:** A department-level agent that handles all external requests. Simple boundary, clear ownership.

**Example:** A "Customer Data Agent" that other teams query via A2A. Internally it uses MCP to access the customer database, CRM API, and analytics tools.

```python
class GatewayAgent:
    """Exposes A2A interface externally, uses MCP tools internally."""

    def __init__(self):
        self.a2a_server = A2AServer(name="customer-data-agent")
        self.mcp_clients = {}

    async def initialize(self):
        # Connect to internal MCP servers
        self.mcp_clients["db"] = await connect_mcp("stdio", ["python", "db_server.py"])
        self.mcp_clients["crm"] = await connect_mcp("streamable_http", "https://crm-mcp.internal")

    @a2a_handler("tasks/send")
    async def handle_task(self, task: Task) -> TaskResult:
        message = task.message.parts[0].text

        # Use MCP tools to fulfill the A2A task
        db_result = await self.mcp_clients["db"].call_tool(
            "query_customer", {"sql": f"SELECT * FROM customers WHERE name LIKE '%{message}%'"}
        )
        crm_result = await self.mcp_clients["crm"].call_tool(
            "get_interactions", {"customer_id": db_result.customer_id}
        )

        return TaskResult(
            state="completed",
            artifacts=[Artifact(parts=[TextPart(text=format_results(db_result, crm_result))])]
        )
```

#### Pattern 2 — Agent Mesh

Multiple agents, each with their own MCP tool connections, communicating via A2A in a peer-to-peer fashion. No central orchestrator.

```mermaid
graph TD
    subgraph "Research Agent"
        RA[A2A Server + Server]
        RMC["MCP: Search, Web Scraper"]
    end

    subgraph "Code Agent"
        CA[A2A Server + Client]
        CMC["MCP: GitHub, Terminal"]
    end

    subgraph "Writing Agent"
        WA[A2A Server + Client]
        WMC["MCP: Docs, Editor"]
    end

    RA <-->|A2A| CA
    CA <-->|A2A| WA
    WA <-->|A2A| RA

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use:** Cross-functional team of specialist agents that collaborate ad-hoc. No single owner.

**Example:** Research agent finds information, passes to code agent for implementation, code agent passes to writing agent for documentation. Each agent decides when to delegate based on its own reasoning.

```python
class SpecialistAgent:
    """Base class for agents in a mesh — each can be both A2A client and server."""

    def __init__(self, name: str, skills: list[str]):
        self.name = name
        self.skills = skills
        self.a2a_server = A2AServer(name=name)
        self.a2a_client = A2AClient()
        self.mcp_tools = {}

    async def should_delegate(self, task_description: str) -> str | None:
        """Use LLM to decide if another agent is better suited."""
        peer_cards = await discover_peers()
        response = await self.llm.generate(
            system="Decide if any peer agent is better suited for this task.",
            user=f"Task: {task_description}\nPeers: {peer_cards}"
        )
        return response.best_peer or None  # None = handle it myself

    @a2a_handler("tasks/send")
    async def handle_task(self, task: Task) -> TaskResult:
        # Check if we should delegate
        best_peer = await self.should_delegate(task.message.parts[0].text)
        if best_peer:
            return await self.a2a_client.send_task(best_peer.url, task.message)

        # Handle it ourselves using our MCP tools
        return await self.execute_with_tools(task)
```

#### Pattern 3 — Hierarchical with Protocols

A supervisor agent uses A2A to delegate to remote specialist agents (which may be in different orgs/teams). Each specialist uses MCP for its own tools.

```mermaid
graph TB
    subgraph "Supervisor Agent"
        SUP[Orchestrator Logic]
    end

    subgraph "Team A Agent"
        TA[A2A Server]
        TAMCP["MCP: Team A Tools"]
    end

    subgraph "Team B Agent"
        TB[A2A Server]
        TBMCP["MCP: Team B Tools"]
    end

    subgraph "External Agent"
        EXT[A2A Server]
        EXTMCP["MCP: External Tools"]
    end

    SUP -->|A2A| TA
    SUP -->|A2A| TB
    SUP -->|A2A| EXT
    TA --> TAMCP
    TB --> TBMCP
    EXT --> EXTMCP

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use:** Enterprise platform where teams own their own agents. The supervisor orchestrates, specialists execute.

**Example:** An "Engineering Manager Agent" delegates code review to the "Backend Team Agent", testing to the "QA Agent", and deployment to the "DevOps Agent". Each team manages their own agent and tools.

```python
class SupervisorAgent:
    """Orchestrates work across team agents via A2A."""

    async def execute_project(self, requirements: str) -> ProjectResult:
        # Decompose into sub-tasks
        sub_tasks = await self.planner.decompose(requirements)

        results = {}
        for sub_task in sub_tasks:
            # Find the best team agent for this sub-task
            agent_card = await self.registry.search(
                required_skills=sub_task.skills, top_k=1
            )[0]

            # Delegate via A2A with streaming for progress
            async for event in self.a2a_client.send_subscribe(
                agent_card.url,
                message=sub_task.to_message(),
                metadata={"project_id": self.project_id, "parent_trace": self.trace_id}
            ):
                if event.type == "TaskArtifactUpdateEvent":
                    results[sub_task.id] = event.artifact

        return self.aggregate(results)
```

#### Pattern 4 — MCP-over-A2A Bridge

Wrapping an MCP server's tools as an A2A agent, so tools are discoverable by agents that only speak A2A. The bridge translates A2A task requests into MCP tool calls and returns results.

```mermaid
graph LR
    subgraph "A2A-Only Agent"
        AA[A2A Client]
    end

    subgraph "Bridge Agent"
        BS[A2A Server]
        BC[MCP Client]
    end

    subgraph "MCP Server"
        MS[MCP Server<br/>Database Tools]
    end

    AA -->|A2A tasks/send| BS
    BS --> BC
    BC -->|MCP tools/call| MS
    MS -->|Result| BC
    BC -->|Result| BS
    BS -->|A2A TaskResult| AA

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use:** Making legacy tool integrations accessible to an A2A-based ecosystem. Existing MCP servers get an A2A wrapper without rewriting.

```python
class MCPtoA2ABridge:
    """Wraps an MCP server's tools as an A2A agent."""

    def __init__(self, mcp_server_config: dict):
        self.mcp_client = None
        self.mcp_config = mcp_server_config
        self.tool_map = {}  # skill_id -> tool_name

    async def initialize(self):
        # Connect to MCP server
        self.mcp_client = await connect_mcp(**self.mcp_config)

        # Discover tools and create A2A skills
        tools = await self.mcp_client.list_tools()
        skills = []
        for tool in tools:
            skill_id = tool.name.replace("_", "-")
            self.tool_map[skill_id] = tool.name
            skills.append(Skill(
                id=skill_id,
                name=tool.name,
                description=tool.description
            ))

        # Generate Agent Card from MCP tools
        self.agent_card = AgentCard(
            name=f"bridge-{self.mcp_config['name']}",
            description=f"A2A bridge to MCP server: {self.mcp_config['name']}",
            capabilities={"streaming": False, "pushNotifications": False},
            skills=skills
        )

    @a2a_handler("tasks/send")
    async def handle_task(self, task: Task) -> TaskResult:
        # Parse the task message to determine which tool to call
        skill_id = task.message.metadata.get("skill_id")
        tool_name = self.tool_map.get(skill_id)

        if not tool_name:
            # Use LLM to match task to tool
            tool_name = await self.match_tool(task.message.parts[0].text)

        # Extract arguments from task message
        args = self.extract_args(task.message)

        # Call MCP tool
        result = await self.mcp_client.call_tool(tool_name, args)

        return TaskResult(
            state="completed",
            artifacts=[Artifact(parts=[TextPart(text=result.content[0].text)])]
        )
```

---

## Reference Architecture — Enterprise Agent Platform

```mermaid
graph TB
    subgraph "Client Applications"
        UI[Chat UI]
        API[API Gateway]
    end

    subgraph "Platform Services"
        GW[Protocol Gateway<br/>MCP + A2A routing]
        AUTH[Auth Service<br/>OAuth 2.1 unified]
        AR[Agent Registry<br/>A2A Agent Cards]
        TR[Tool Registry<br/>MCP Servers]
        OE[Orchestration Engine<br/>Task decomposition + routing]
    end

    subgraph "Execution"
        RT1[Agent Runtime 1]
        RT2[Agent Runtime 2]
        RT3[Agent Runtime N]
    end

    subgraph "Observability"
        OT[OpenTelemetry]
        COST[Cost Attribution]
        DASH[Dashboards]
    end

    subgraph "Data"
        PG[(PostgreSQL)]
        REDIS[(Redis)]
        S3[(S3 Artifacts)]
    end

    UI --> GW
    API --> GW
    GW --> AUTH
    GW --> AR
    GW --> TR
    GW --> OE
    OE --> RT1
    OE --> RT2
    OE --> RT3
    RT1 -->|MCP| T1[MCP Server A]
    RT2 -->|MCP| T2[MCP Server B]
    RT1 -->|A2A| RT2
    RT2 -->|A2A| RT3
    RT1 --> OT
    RT2 --> OT
    OT --> COST
    OT --> DASH
    AR --> PG
    TR --> PG
    OE --> REDIS
    RT1 --> S3

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Decision Framework

| Scenario | Use MCP | Use A2A | Use Both |
|----------|---------|---------|----------|
| Agent needs database access | Yes | No | — |
| Two agents on same team collaborate | Maybe | Yes | Maybe |
| Cross-org agent delegation | No | Yes | Yes |
| Exposing tools to any agent | Yes | — | Maybe |
| Building agent marketplace | — | Yes | Yes |
| Single agent with tools | Yes | No | — |
| Legacy tool needs agent access | Yes (native) | No (use bridge) | Bridge pattern |
| Supervisor orchestrating specialists | No | Yes | Yes |

**Rule of thumb:** If you're connecting an agent to a capability it calls directly, use MCP. If you're connecting two autonomous entities that negotiate and delegate, use A2A.

---

## Cross-Cutting Concerns

### Gateway Agent Interaction Flow

```mermaid
sequenceDiagram
    participant EA as External Agent
    participant GW as Gateway Agent
    participant MC as MCP Client
    participant MS as MCP Server

    EA->>GW: A2A tasks/send
    GW->>GW: Parse task
    GW->>MC: Prepare tool call
    MC->>MS: tools/call
    MS-->>MC: Tool result
    MC-->>GW: Structured data
    GW->>GW: Format response
    GW-->>EA: A2A TaskResult
```

### Unified Auth

Both MCP and A2A should authenticate through the same OAuth 2.1 provider:

```python
# Single token works for both MCP tool calls and A2A task delegation
token = await auth_service.get_token(
    scopes=["agent:invoke", "tool:use"],
    subject="supervisor-agent",
    audience=["data-agent", "database-mcp-server"]
)

# Use for A2A
a2a_client.send_task(url, message, auth=token)

# Use for MCP
mcp_client.call_tool("query", args, auth=token)
```

### Distributed Tracing

Trace ID propagates across A2A hops and MCP tool calls:

```mermaid
sequenceDiagram
    participant Client
    participant Agent A
    participant MCP Tool
    participant Agent B

    Client->>Agent A: Task (trace_id=abc123)
    Agent A->>MCP Tool: tools/call (trace_id=abc123)
    MCP Tool-->>Agent A: Result
    Agent A->>Agent B: A2A delegate (trace_id=abc123, parent_span=agent-a)
    Agent B->>MCP Tool: tools/call (trace_id=abc123)
    MCP Tool-->>Agent B: Result
    Agent B-->>Agent A: A2A result
    Agent A-->>Client: Final result

    Note over Client,MCP Tool: All spans linked by trace_id=abc123
```

### Error Propagation

Errors in MCP tool calls should surface through A2A task results:

```python
async def handle_task_with_error_propagation(task: Task) -> TaskResult:
    try:
        tool_result = await mcp_client.call_tool("risky_operation", args)
        return TaskResult(state="completed", artifacts=[tool_result])
    except MCPToolError as e:
        # Convert MCP error to A2A task failure with context
        return TaskResult(
            state="failed",
            error={
                "code": -32000,
                "message": f"Tool execution failed: {e.message}",
                "data": {"tool": "risky_operation", "mcp_error": e.data}
            }
        )
```

### Context Window Management

When passing context across agent boundaries, summarize when the context is too large:

```python
async def prepare_handoff_context(context: dict, max_tokens: int = 4000) -> dict:
    """Compress context before passing to another agent via A2A."""
    token_count = count_tokens(context)
    if token_count > max_tokens:
        summary = await llm.generate(
            system="Summarize this context concisely.",
            user=json.dumps(context)
        )
        return {"summary": summary, "original_token_count": token_count}
    return context
```

### Cost Attribution

Track costs across the full delegation chain:

```python
cost_chain = [
    {"agent": "supervisor", "tokens_in": 500, "tokens_out": 200, "cost_usd": 0.01},
    {"agent": "data-agent", "tool": "database-query", "tokens_in": 300, "tokens_out": 150, "cost_usd": 0.008},
    {"agent": "data-agent", "tool": "search-api", "api_calls": 3, "cost_usd": 0.003},
]
total_cost = sum(step["cost_usd"] for step in cost_chain)
```

---

## Code Implementation

### Complete Example: A2A Agent Using MCP Tools

A full agent that receives A2A tasks, uses MCP to query a database, and returns structured results.

```python
import asyncio
import json
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from http.server import HTTPServer, BaseHTTPRequestHandler

class DataAgent:
    """A2A agent that uses MCP to query a database."""

    def __init__(self, port: int = 8001):
        self.port = port
        self.mcp_session = None
        self.tasks = {}

    async def setup_mcp(self):
        """Connect to MCP database server."""
        transport = await stdio_client("python", "db_mcp_server.py")
        self.mcp_session = ClientSession(transport[0], transport[1])
        await self.mcp_session.initialize()

        tools = await self.mcp_session.list_tools()
        print(f"Connected to MCP server with tools: {[t.name for t in tools.tools]}")

    def get_agent_card(self) -> dict:
        return {
            "name": "data-agent",
            "description": "Queries databases and returns structured data",
            "url": f"http://localhost:{self.port}/a2a",
            "capabilities": {"streaming": False, "pushNotifications": False},
            "skills": [
                {
                    "id": "query-data",
                    "name": "Query Data",
                    "description": "Execute a database query and return results",
                    "tags": ["database", "sql", "data"]
                }
            ],
            "authentication": {"schemes": ["bearer"]}
        }

    async def handle_task(self, params: dict) -> dict:
        """Process an A2A task using MCP tools."""
        task_id = params["id"]
        message_text = params["message"]["parts"][0]["text"]

        # Use MCP to query the database
        result = await self.mcp_session.call_tool(
            "execute_query",
            {"sql": message_text}
        )

        # Format as A2A task result
        return {
            "id": task_id,
            "status": {"state": "completed"},
            "artifacts": [
                {
                    "name": "query-results",
                    "parts": [{"type": "text", "text": result.content[0].text}]
                }
            ]
        }


class DataAgentHandler(BaseHTTPRequestHandler):
    """HTTP handler for A2A protocol."""

    agent = None  # Set before starting server

    def do_GET(self):
        if self.path == "/.well-known/agent.json":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(self.agent.get_agent_card()).encode())

    def do_POST(self):
        if self.path == "/a2a":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = body.get("method")

            if method == "tasks/send":
                result = asyncio.run(self.agent.handle_task(body["params"]))
                response = {"jsonrpc": "2.0", "id": body["id"], "result": result}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
```

### MCP-to-A2A Bridge Implementation

```python
class MCPBridge:
    """Wraps MCP server tools as an A2A-agent."""

    def __init__(self, server_name: str, transport_config: dict):
        self.server_name = server_name
        self.transport_config = transport_config
        self.mcp_session = None
        self.tools = []

    async def initialize(self):
        """Connect to MCP server and discover tools."""
        if self.transport_config["type"] == "stdio":
            transport = await stdio_client(
                self.transport_config["command"],
                self.transport_config.get("args", [])
            )
        self.mcp_session = ClientSession(transport[0], transport[1])
        await self.mcp_session.initialize()
        tools_resp = await self.mcp_session.list_tools()
        self.tools = tools_resp.tools

    def to_agent_card(self) -> dict:
        """Generate A2A Agent Card from MCP tools."""
        skills = []
        for tool in self.tools:
            skills.append({
                "id": tool.name.replace("_", "-"),
                "name": tool.name,
                "description": tool.description,
                "tags": ["mcp-bridge", self.server_name]
            })

        return {
            "name": f"{self.server_name}-bridge",
            "description": f"A2A bridge to MCP server: {self.server_name}",
            "url": f"http://localhost:8002/a2a",
            "capabilities": {"streaming": False, "pushNotifications": False},
            "skills": skills
        }

    async def execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Call an MCP tool and return the result."""
        result = await self.mcp_session.call_tool(tool_name, arguments)
        return result.content[0].text
```

---

## Interview Angle

**Q: Design a system where agents from different organizations collaborate on a task.**

A: Use A2A for inter-org agent discovery and task delegation. Each org's agent uses MCP internally for its tools. A gateway agent per org handles external A2A requests. Unified OAuth with scoped tokens for auth. Distributed tracing with propagated trace IDs for observability.

**Q: How do you trace a request that crosses MCP and A2A boundaries?**

A: Assign a trace ID at the entry point. Propagate it in A2A message metadata and MCP request headers. Use OpenTelemetry to collect spans from both protocols. Link spans by trace ID in your observability dashboard.

**Q: When would you expose a capability via MCP (as a tool) vs A2A (as an agent)?**

A: MCP for direct tool access — when an agent needs to call a function (database query, API call, file operation). A2A for peer communication — when another agent needs to delegate a complex task that requires reasoning, multi-step execution, or its own tool access.

**Q: Explain the agent interoperability stack — where does each protocol fit?**

A: Four layers: LLM (reasoning) → MCP (tool access) → Framework (orchestration logic) → A2A (inter-agent communication). MCP connects agents to tools. A2A connects agents to agents. The framework handles the reasoning loop in between.

**Q: How do you handle auth when an A2A agent delegates to another agent that uses MCP tools?**

A: Unified OAuth provider issues scoped tokens that propagate through the delegation chain. Each hop gets a token with only the permissions it needs. This avoids credential sprawl and enables full audit trails.

---

## Common Mistakes

!!! warning "Watch Out"
    - **Using A2A for simple tool calls:** MCP is simpler and lower-latency for direct tool access. Don't add A2A overhead when a direct MCP call suffices.
    - **Using MCP for inter-agent communication:** MCP is for tools, not peers. If two autonomous agents need to negotiate and delegate, use A2A.
    - **No unified auth across protocols:** Separate token systems create security gaps and make audit trails incomplete.
    - **Missing distributed tracing:** Can't debug failures that span protocol boundaries without trace propagation.
    - **Over-engineering with both protocols:** If a single agent with MCP tools solves the problem, don't add A2A just because it exists.

---

## Connections

- **[MCP Deep Dive](mcp-deep-dive.md):** Full protocol details for MCP — transport, security, advanced features
- **[A2A Deep Dive](a2a-deep-dive.md):** Full protocol details for A2A — Agent Cards, task lifecycle, streaming
- **[Tool Use](tool-use.md):** MCP is the standardized implementation of tool use
- **[Multi-Agent Orchestration](multi-agent-orchestration.md):** A2A enables multi-agent systems across organizational boundaries
- **[Agent Architectures](agent-architectures.md):** How MCP and A2A fit into ReAct, Supervisor, and other patterns
- **[LLM Observability](../production-patterns/llm-observability.md):** Distributed tracing across protocol boundaries

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In the agent interoperability stack, which layer does MCP operate at?", "options": ["Inter-agent communication layer", "Agent-to-tool communication layer", "Orchestration logic layer", "LLM reasoning layer"], "correct": 1, "explanation": "MCP operates at the agent-to-tool communication layer. It provides a standardized protocol for agents to discover and invoke external tools (databases, APIs, file systems). A2A operates at the inter-agent communication layer above it."}, {"question": "Which integration pattern should you use when making an existing MCP server accessible to agents that only speak A2A?", "options": ["Gateway Agent pattern", "Agent Mesh pattern", "Hierarchical with Protocols pattern", "MCP-over-A2A Bridge pattern"], "correct": 3, "explanation": "The MCP-over-A2A Bridge pattern wraps an MCP server&#39;s tools as an A2A agent. The bridge translates A2A task requests into MCP tool calls and returns results. This lets A2A-only agents access MCP tools without modification."}, {"question": "Why is unified OAuth important when using both MCP and A2A?", "options": ["It reduces the number of API keys to manage", "It enables scoped token propagation through delegation chains and complete audit trails", "MCP requires OAuth while A2A uses API keys", "It makes the system faster"], "correct": 1, "explanation": "Unified OAuth ensures that scoped tokens propagate through the full delegation chain (A2A hop → MCP tool call → A2A hop). This provides least-privilege access at each step and enables complete audit trails across both protocols. Separate auth systems create security gaps."}, {"question": "When should you use MCP instead of A2A for a capability?", "options": ["When another agent needs to delegate a complex multi-step task", "When an agent needs to directly call a function like a database query", "When agents from different organizations need to communicate", "When you need streaming task updates"], "correct": 1, "explanation": "MCP is for direct tool access — when an agent needs to call a function (database query, API call, file system operation). A2A is for peer communication between agents that need to delegate complex tasks requiring reasoning, multi-step execution, or their own tool access."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="mcp-a2a-integration" data-cards='[{"front": "What is the agent interoperability stack?", "back": "Four layers: LLM reasoning (Layer 1), MCP for agent-to-tool communication (Layer 2), orchestration framework (Layer 3), and A2A for inter-agent communication (Layer 4). MCP and A2A operate at different levels of this stack."}, {"front": "What are the four MCP+A2A integration patterns?", "back": "Gateway Agent (single A2A interface with internal MCP tools), Agent Mesh (peer-to-peer with each agent having MCP tools), Hierarchical with Protocols (supervisor delegates via A2A to specialists), and MCP-over-A2A Bridge (wrapping MCP tools as an A2A agent)."}, {"front": "When would you use the Gateway Agent pattern?", "back": "When a department-level agent handles all external requests via A2A and fulfills them using MCP tool connections internally. Creates a simple boundary with clear ownership."}, {"front": "What is the MCP-over-A2A Bridge pattern?", "back": "Wraps an MCP server's tools as an A2A agent by translating A2A task requests into MCP tool calls and returning results. Lets A2A-only agents access MCP tools without rewriting."}, {"front": "Why is unified OAuth important across MCP and A2A?", "back": "It enables scoped token propagation through the full delegation chain — A2A hop to MCP tool call to A2A hop — providing least-privilege access at each step and complete audit trails."}, {"front": "How do you trace requests across MCP and A2A boundaries?", "back": "Assign a trace ID at the entry point, propagate it in A2A message metadata and MCP request headers, and use OpenTelemetry to collect spans from both protocols linked by trace ID."}, {"front": "What is the rule of thumb for MCP vs A2A?", "back": "If connecting an agent to a capability it calls directly, use MCP. If connecting two autonomous entities that negotiate and delegate, use A2A."}, {"front": "How is context passed across agent boundaries via A2A?", "back": "When context exceeds the token limit, summarize before passing to the other agent. The summary preserves key decisions and facts while discarding verbose intermediate reasoning."}, {"front": "What is a common mistake with MCP and A2A integration?", "back": "Over-engineering with both protocols when a single agent with MCP tools solves the problem. Add A2A only when you need inter-agent delegation across organizational boundaries."}, {"front": "How do errors propagate across MCP and A2A boundaries?", "back": "MCP tool errors should be caught and converted to A2A task failure responses with context, including the tool name, MCP error details, and a descriptive message so the calling agent can handle gracefully."}]'></div>
