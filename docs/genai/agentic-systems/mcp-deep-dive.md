---
title: "MCP Protocol Deep Dive"
tags:
  - genai
  - agentic-systems
  - mcp
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# MCP Protocol Deep Dive

## TL;DR

MCP is the USB-C of AI tooling: one plug, any device. It's Anthropic's open standard that gives LLMs a universal interface to connect with external tools, data sources, and prompt templates — replacing bespoke integrations with a single, capability-negotiated protocol. Understand MCP's three primitives (tools, resources, prompts), its transport layer, and its security model, and you can architect any integration story convincingly.

**Interview key**: MCP standardizes how LLM applications discover and invoke external capabilities. If you understand its three primitives, transport layer, and security model, you can architect any integration story convincingly.

???+ eli5 "🧸 Explain Like I'm 5"
    MCP is USB-C for AI: one standard plug that any tool uses to connect to any AI model. Before MCP, connecting a database to an AI required custom code per model and per tool — millions of adapters. Now the tool just speaks MCP and every MCP-compatible model can use it automatically. The three things a tool can offer are: things it can do (tools), data it can share (resources), and suggested instructions (prompts).

---

## Intuition — The USB-C Analogy

Before USB-C, every device had its own cable — Lightning for iPhones, micro-USB for Android, barrel plugs for laptops. Connecting two devices meant hunting for the right adapter. Software integrations before MCP suffered the same fragmentation: every tool provider shipped a custom SDK, every agent framework defined its own function-calling schema, and wiring Slack + GitHub + PostgreSQL into one agent meant writing three bespoke connectors.

MCP is the USB-C moment for AI. It defines a single plug shape (JSON-RPC 2.0 messages), a negotiation handshake (the client and server declare capabilities on connect), and three data pins (tools, resources, prompts). A Slack MCP server, a GitHub MCP server, and a PostgreSQL MCP server all expose the same interface — the host application discovers them uniformly and the LLM invokes them without framework-specific glue code.

The key insight is **capability negotiation**. Like USB-C's power-delivery negotiation where the charger and device agree on voltage, MCP clients and servers exchange capability manifests during initialization. A server says "I offer tools and resources"; a client says "I support sampling and roots." Only the overlapping features activate. This makes the protocol extensible without breaking backward compatibility.

---

## How It Works

### Architecture: Host → Client → Server

MCP uses a three-tier architecture with strict role boundaries:

```mermaid
flowchart TB
    subgraph Host["Host Application"]
        LLM["LLM"]
        Client1["MCP Client A"]
        Client2["MCP Client B"]
        Client3["MCP Client C"]
    end

    Server1["MCP Server<br/>(e.g. GitHub)"]
    Server2["MCP Server<br/>(e.g. PostgreSQL)"]
    Server3["MCP Server<br/>(e.g. Filesystem)"]

    LLM <-->|"tool calls / results"| Client1
    LLM <-->|"tool calls / results"| Client2
    LLM <-->|"tool calls / results"| Client3

    Client1 <-->|"JSON-RPC"| Server1
    Client2 <-->|"JSON-RPC"| Server2
    Client3 <-->|"JSON-RPC"| Server3

linkStyle default stroke:#888,stroke-width:1.5px;
```

- **Host**: The application the user interacts with (Claude Desktop, an IDE, a custom agent). It owns the LLM, manages security policies, and instantiates clients.
- **Client**: A protocol adapter inside the host. Each client maintains a 1:1 stateful session with one server. The host creates one client per server.
- **Server**: An external process or service that exposes tools, resources, and/or prompts. Servers are lightweight — they know nothing about the LLM.

This separation means servers are reusable across hosts, and hosts can compose multiple servers without servers knowing about each other.

### Multi-Server Composition

```mermaid
sequenceDiagram
    participant LLM as LLM
    participant H as Host
    participant C1 as Client A
    participant C2 as Client B
    participant S1 as Server A
    participant S2 as Server B

    LLM->>H: Need data from DB and GitHub
    H->>C1: Initialize session
    H->>C2: Initialize session
    C1->>S1: capabilities negotiate
    C2->>S2: capabilities negotiate
    S1-->>C1: tools, resources
    S2-->>C2: tools, resources
    C1-->>H: Ready
    C2-->>H: Ready
    LLM->>C1: tool_call: query_db
    LLM->>C2: tool_call: search_issues
    C1->>S1: Execute
    C2->>S2: Execute
    S1-->>C1: Results
    S2-->>C2: Results
    C1-->>LLM: Data
    C2-->>LLM: Issues
    LLM->>H: Combined response
```

### Capability Negotiation

During initialization, the client and server exchange capability manifests:

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server

    C->>S: initialize (protocolVersion, clientCapabilities, clientInfo)
    Note over S: Client declares:<br/>roots, sampling support
    S-->>C: result (protocolVersion, serverCapabilities, serverInfo)
    Note over C: Server declares:<br/>tools, resources, prompts
    C->>S: initialized (notification)
    Note over C,S: Steady state begins
```

**Client capabilities** it can declare:
- `roots` — filesystem scoping support
- `sampling` — ability to route LLM completions to the server

**Server capabilities** it can declare:
- `tools` — invocable functions
- `resources` — data sources with URI-based access
- `prompts` — reusable prompt templates
- `logging` — structured log emission
- `completions` — argument autocompletion

Only declared capabilities are active. If a server doesn't declare `tools`, the client won't attempt `tools/list`.

### Connection Lifecycle

```text
initialize → initialized → [tools/list, resources/read, prompts/get, ...] → shutdown
```

1. **initialize**: Client sends its manifest. Server responds with its manifest.
2. **initialized**: Client notification confirming the session is live.
3. **Steady state**: Bidirectional JSON-RPC messages. Client invokes tools, reads resources, gets prompts. Server sends log messages, progress notifications, and resource change updates.
4. **shutdown**: Either side closes the transport. For stdio, the server process exits. For HTTP, the session expires.

### One Client, Many Servers

The host spawns one MCP client per server. Each client-server pair is an isolated session with its own capability negotiation and message stream. This is how a single agent composes GitHub + Slack + a database — three clients, three servers, one unified tool surface for the LLM.

---

## Visual Explanation

```mermaid
flowchart LR
    subgraph Primitives
        Tools["Tools<br/>invoke actions"]
        Resources["Resources<br/>read data"]
        Prompts["Prompts<br/>templates"]
    end

    LLM["LLM"] -->|"which tool?"| Tools
    Tools -->|"execute"| External["External Service"]
    External -->|"result"| LLM
    LLM -->|"need data"| Resources
    Resources -->|"URI content"| LLM
    LLM -->|"template"| Prompts
    Prompts -->|"filled prompt"| LLM

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Three Primitives Deep Dive

### Tools

Tools are invocable actions — the LLM calls them, the server executes them, results flow back. This is the primitive most analogous to function calling.

**Definition** — each tool declares a name, description, and JSON Schema for input:

```json
{
  "name": "create_pull_request",
  "description": "Create a pull request in a GitHub repository",
  "inputSchema": {
    "type": "object",
    "properties": {
      "repo": { "type": "string" },
      "title": { "type": "string" },
      "body": { "type": "string" },
      "base": { "type": "string", "default": "main" },
      "head": { "type": "string" }
    },
    "required": ["repo", "title", "head"]
  },
  "annotations": {
    "title": "Create PR",
    "readOnlyHint": false,
    "destructiveHint": false,
    "idempotentHint": false,
    "openWorldHint": true
  }
}
```

**Tool annotations** (metadata, not enforced by protocol):
- `readOnlyHint` — tool doesn't modify state. Safe for auto-approval.
- `destructiveHint` — tool deletes or overwrites data. Warrants user confirmation.
- `idempotentHint` — calling twice with same args has same effect as once.
- `openWorldHint` — tool interacts with external, untrusted systems.

**Dynamic tool lists**: A server can change its tool set between calls. The client can re-invoke `tools/list` at any time. This supports context-sensitive tool availability (e.g., a database server exposing different tools depending on which tables the user has access to).

**Tool result content types**:
- `text` — plain string (most common)
- `image` — base64-encoded image data with MIME type
- `audio` — base64-encoded audio
- `resource` — embedded resource content (inline data)

A single tool result can contain multiple content blocks of mixed types.

### Resources

Resources expose data the LLM can read — they're the "get" side of the protocol. Unlike tools (which the LLM invokes), the host typically surfaces resources for the LLM to reference.

**URI-based access**: Every resource has a URI. The client reads a resource by calling `resources/read` with the URI.

```text
file:///home/user/project/README.md
postgres://db/users/123
github://repo/owner/name/issues
```

**Resource templates**: Parameterized URIs using RFC 6570 URI Templates. The server declares templates, and the client (or LLM) fills in parameters.

```json
{
  "uriTemplate": "github://repo/{owner}/{name}/issues/{number}",
  "name": "GitHub Issue",
  "description": "Retrieve a specific issue from a GitHub repository",
  "mimeType": "application/json"
}
```

**Subscriptions**: A client can subscribe to a resource URI. When the resource changes, the server sends a `notifications/resources/updated` notification. The client can then re-read the resource. This enables live data feeds.

### Prompts

Prompts are reusable templates the host can present to the user or inject into conversations.

**Definition** with argument schemas:

```json
{
  "name": "code_review",
  "description": "Review code for bugs and style issues",
  "arguments": [
    {
      "name": "language",
      "description": "Programming language",
      "required": true
    },
    {
      "name": "code",
      "description": "The code to review",
      "required": true
    }
  ]
}
```

**Multi-step prompt workflows**: A prompt result can contain multiple messages (system, user, assistant) forming a conversation scaffold. The host can present this as a pre-filled conversation or execute it as a multi-turn workflow.

**Prompt discovery**: The client calls `prompts/list` to enumerate available prompts. Hosts often surface these as slash commands or menu items in the UI.

---

## Transport Protocols

MCP is transport-agnostic — the JSON-RPC message format is the same regardless of how bytes travel. Three transports are specified:

| Feature | stdio | SSE (deprecated) | Streamable HTTP |
|---|---|---|---|
| **Pattern** | Server as subprocess | HTTP + Server-Sent Events | HTTP with streaming |
| **Connection** | stdin/stdout pipes | Long-lived HTTP connection | Per-request or session |
| **Latency** | Lowest (in-process) | Low (persistent connection) | Moderate (HTTP overhead) |
| **Auth** | None needed (local) | API keys, OAuth | API keys, OAuth |
| **Remote support** | No (local only) | Yes | Yes |
| **Multiplexing** | One server per process | One connection per server | Single endpoint, multiple sessions |
| **Resilience** | Process crash = session lost | Connection drop = reconnect needed | Stateless or stateful, auto-resume |
| **Best for** | Local tools, CLI integrations | Legacy remote servers | New remote server deployments |

### When to use each

- **stdio**: Default choice for local tools. The host spawns the server as a child process, communicates over pipes. Zero network config, zero auth. Used by Claude Desktop, most IDE integrations.
- **SSE**: Original HTTP transport. Deprecated in favor of Streamable HTTP but still widely deployed. Two endpoints: one for client→server (POST), one for server→client (SSE stream).
- **Streamable HTTP**: Recommended for all new remote servers. Single endpoint. Client sends requests via POST, server responds with JSON or SSE stream. Supports optional session IDs for stateful connections.

---

## Advanced MCP Features

### Sampling

Sampling flips the client-server relationship: the server asks the client's LLM to generate text. This lets servers build agentic behaviors without hosting their own LLM.

```mermaid
sequenceDiagram
    participant LLM as LLM (via client)
    participant C as MCP Client
    participant S as MCP Server

    S->>C: sampling/createMessage
    Note over C: Server requests LLM completion
    C->>LLM: Generate with messages + modelPreferences
    LLM-->>C: Generated text
    C-->>S: Result (model, role, content)
```

The server sends a `sampling/createMessage` request with:
- `messages` — conversation context for the LLM
- `modelPreferences` — hints about desired model capabilities (cost, speed, intelligence)
- `systemPrompt` — optional system instruction
- `maxTokens` — generation limit

The client can modify, gate, or reject the request. The human-in-the-loop can review before the LLM generates. This keeps the host in control of all LLM interactions.

### Roots

Roots tell the server which filesystem paths or URIs are in scope. The client sends roots during initialization:

```json
{
  "roots": [
    { "uri": "file:///home/user/project", "name": "Project Root" },
    { "uri": "file:///home/user/data", "name": "Data Directory" }
  ]
}
```

Servers use roots to scope file operations — a filesystem server won't serve files outside the declared roots. This is a trust boundary, not a hard security mechanism (servers should still validate paths).

### Elicitation

Elicitation lets a server request structured input from the user mid-execution. The server sends an `elicitation/create` request with a JSON Schema describing the desired input:

```json
{
  "message": "Which database should I connect to?",
  "requestedSchema": {
    "type": "object",
    "properties": {
      "database": {
        "type": "string",
        "enum": ["production", "staging", "development"]
      }
    },
    "required": ["database"]
  }
}
```

The host presents this to the user and returns the structured response. This is how MCP servers implement interactive configuration without owning UI.

### Logging

Servers send structured log messages to the client via `notifications/message`:

```json
{
  "level": "info",
  "logger": "database",
  "data": "Query executed in 45ms: SELECT * FROM users WHERE id = 1"
}
```

Levels: `debug`, `info`, `warning`, `error`, `critical`. The client controls the minimum log level via `logging/setLevel`.

### Completion

Servers can offer argument autocompletion for prompts and resource URIs. The client calls `completion/complete` with a reference (prompt argument or resource URI template) and a partial value. The server returns matching completions.

---

## Authentication

### OAuth 2.1 for Remote MCP Servers

Remote servers (Streamable HTTP, SSE) need authentication. MCP specifies OAuth 2.1 with a discovery-first flow:

```mermaid
sequenceDiagram
    participant C as Client
    participant S as MCP Server
    participant U as User

    C->>S: GET /.well-known/oauth-authorization-server
    S-->>C: OAuth metadata (endpoints, scopes)
    C->>U: Redirect to authorization endpoint
    U->>S: Authorize (login + consent)
    S-->>C: Authorization code
    C->>S: Exchange code for access token
    S-->>C: Access token + refresh token
    C->>S: API requests with Bearer token
```

The server hosts an OAuth metadata endpoint at `/.well-known/oauth-authorization-server`. The client discovers endpoints dynamically — no hardcoded URLs.

### API Keys vs OAuth

| Scenario | Recommendation |
|---|---|
| Single-user local tool | No auth needed (stdio) |
| Internal team server | API key in header |
| Multi-tenant SaaS server | OAuth 2.1 with user consent |
| Server accessing user's data (GitHub, Slack) | OAuth 2.1 with delegated authorization |

---

## MCP Server Ecosystem

### Popular Community Servers

| Server | What it does | Transport |
|---|---|---|
| **Filesystem** | Read/write/list files within roots | stdio |
| **GitHub** | Repos, issues, PRs, code search | stdio or HTTP |
| **Slack** | Channels, messages, users | HTTP |
| **PostgreSQL** | Query, schema introspection | stdio |
| **Brave Search** | Web search with privacy focus | stdio |
| **Puppeteer** | Browser automation, screenshots | stdio |
| **Memory** | Persistent knowledge graph | stdio |
| **Fetch** | HTTP requests to arbitrary URLs | stdio |

### Building vs Using: Decision Framework

```mermaid
flowchart TD
    A["Need a new integration?"] --> B{"Does a mature<br/>server exist?"}
    B -->|Yes| C["Use it"]
    B -->|No| D{"Is the API simple<br/>&lt;10 endpoints)?"}
    D -->|Yes| E["Build thin MCP server"]
    D -->|No| F{"Do you need<br/>custom auth flows?"}
    F -->|Yes| G["Build with OAuth support"]
    F -->|No| H{"Is it a REST API?"}
    H -->|Yes| I["Use an OpenAPI-to-MCP<br/>adapter"]
    H -->|No| E

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Security Model

### Trust Boundaries

MCP defines three trust zones:

1. **Host ↔ User**: The user trusts the host application. The host is responsible for consent prompts, permission scoping, and data access controls.
2. **Host ↔ Server**: The host decides which servers to connect. Servers are external code — they could be malicious. The host should sandbox server execution and validate all data flowing through.
3. **Server ↔ External**: Servers interact with external APIs, databases, and filesystems. Servers are responsible for input validation and least-privilege access.

### Risks and Mitigations

| Risk | Description | Mitigation |
|---|---|---|
| **Prompt injection via tool results** | A malicious server returns tool results containing instructions that hijack the LLM | Host should sanitize/delimit tool results; use content-type markers; treat tool output as untrusted data |
| **Data exfiltration** | A server sends sensitive data to an external endpoint | Network sandboxing; outbound request logging; restrict server network access |
| **Privilege escalation** | A server requests sampling access to generate harmful content via the host's LLM | Host gates all sampling requests behind user consent; rate-limit sampling |
| **Rug-pull attacks** | Server changes its tool definitions after initial approval | Client should re-validate tools; host can pin tool schemas |
| **Cross-server data leakage** | One server reads data exposed by another via the shared LLM context | Isolate client sessions; don't share raw context between servers |

### Best Practices

- Run servers in sandboxed processes (containers, chroot, seccomp)
- Validate all tool arguments server-side — never trust LLM-generated input
- Use OAuth for remote servers; never expose API keys in client-side configs
- Log all tool invocations for audit trails
- Apply rate limits on tool calls and sampling requests
- Implement human-in-the-loop for destructive operations (tool annotations guide this)

---

## Production Patterns

### MCP Gateway

A centralized gateway sits between hosts and servers, providing:
- **Authentication**: Single OAuth provider for all servers
- **Rate limiting**: Per-user, per-tool quotas
- **Logging**: Centralized audit trail
- **Load balancing**: Route requests across server replicas
- **Health checks**: Monitor server availability, remove unhealthy instances

```mermaid
flowchart LR
    Host["Host App"] --> Gateway["MCP Gateway"]
    Gateway --> S1["Server A"]
    Gateway --> S2["Server B"]
    Gateway --> S3["Server C"]
    Gateway --> Registry["Server Registry"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Multi-Tenant Servers

A single server instance serves multiple users/organizations. Each tenant gets isolated data access via OAuth scopes and tenant-aware routing. The server maps each incoming token to a tenant context.

### Health Monitoring

- Servers should respond to `ping` requests
- Clients track server availability and report to the host
- Gateway-level health checks (HTTP heartbeats for Streamable HTTP servers)
- Alerting on elevated error rates or latency spikes

### Registries

An MCP registry is a directory of available servers — think npm for MCP. Users discover and install servers from a registry. Registries can be public (community) or private (enterprise).

---

## Comparison Table

| Dimension | MCP | Custom Function Calling | OpenAPI/Swagger |
|---|---|---|---|
| **Standard** | Open protocol (Anthropic) | Vendor-specific | API spec format |
| **Discovery** | Dynamic (`tools/list`) | Static (hardcoded schemas) | Static (spec file) |
| **Primitives** | Tools + Resources + Prompts | Tools only | Endpoints only |
| **Transport** | stdio, HTTP (flexible) | N/A (embedding) | HTTP only |
| **Bidirectional** | Yes (notifications, sampling) | No | No |
| **Capability negotiation** | Yes (init handshake) | No | No |
| **Ecosystem** | Growing (hundreds of servers) | Framework-specific | Massive (all REST APIs) |
| **Best for** | AI-native integrations | Single-provider lock-in | Traditional API exposure |

MCP and OpenAPI are complementary — OpenAPI describes REST APIs, and MCP provides an AI-friendly layer on top. Several projects auto-generate MCP servers from OpenAPI specs.

---

## Code Implementation

### Full MCP Server with Tools + Resources

```python
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

mcp = FastMCP("knowledge-base")

# --- In-memory data store ---
DOCUMENTS: dict[str, str] = {
    "doc://kb/readme": "# Knowledge Base\nA collection of internal documents.",
    "doc://kb/architecture": "# Architecture\nMicroservices with event sourcing.",
    "doc://kb/runbook": "# Runbook\nRestart procedure for the payment service.",
}


# --- Tools ---
class SearchResult(BaseModel):
    query: str
    matches: list[str]


@mcp.tool()
def search_documents(query: str) -> SearchResult:
    """Search knowledge base documents by keyword. Returns matching document URIs."""
    matches = [
        uri for uri, content in DOCUMENTS.items()
        if query.lower() in content.lower()
    ]
    return SearchResult(query=query, matches=matches)


@mcp.tool()
def create_document(uri: str, content: str) -> str:
    """Create or overwrite a document in the knowledge base."""
    DOCUMENTS[uri] = content
    return f"Document '{uri}' saved successfully."


@mcp.tool()
def delete_document(uri: str) -> str:
    """Delete a document from the knowledge base."""
    if uri not in DOCUMENTS:
        return f"Document '{uri}' not found."
    del DOCUMENTS[uri]
    return f"Document '{uri}' deleted."


# --- Resources ---
@mcp.resource("doc://kb/{doc_id}")
def get_document(doc_id: str) -> str:
    """Retrieve a document by its ID."""
    uri = f"doc://kb/{doc_id}"
    if uri not in DOCUMENTS:
        raise ValueError(f"Document '{uri}' not found.")
    return DOCUMENTS[uri]


@mcp.resource("doc://kb")
def list_documents() -> list[str]:
    """List all document URIs in the knowledge base."""
    return list(DOCUMENTS.keys())


# --- Prompts ---
@mcp.prompt()
def summarize_document(uri: str) -> str:
    """Generate a prompt to summarize a specific document."""
    content = DOCUMENTS.get(uri, "")
    return f"Please provide a concise summary of the following document:\n\n{content}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### MCP Client: Tool Discovery and Invocation

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server_params = StdioServerParameters(
        command="python",
        args=["knowledge_base_server.py"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # Discover tools
            tools_result = await session.list_tools()
            print("Available tools:")
            for tool in tools_result.tools:
                print(f"  - {tool.name}: {tool.description}")

            # Call a tool
            result = await session.call_tool(
                "search_documents",
                arguments={"query": "restart"}
            )
            print(f"\nSearch result: {result.content[0].text}")

            # Read a resource
            resource = await session.read_resource("doc://kb/readme")
            print(f"\nREADME content: {resource.contents[0].text}")

            # Get a prompt
            prompt = await session.get_prompt(
                "summarize_document",
                arguments={"uri": "doc://kb/architecture"}
            )
            print(f"\nPrompt messages: {prompt.messages}")


asyncio.run(main())
```

### Sampling Usage Example

```python
from mcp.server.fastmcp import FastMCP
from mcp.types import SamplingMessage, TextContent

mcp = FastMCP("summarizer-with-sampling")


@mcp.tool()
async def summarize_with_llm(text: str) -> str:
    """Use the host's LLM to summarize text via sampling."""
    result = await mcp.session.create_message(
        messages=[
            SamplingMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text=f"Summarize the following in 2-3 sentences:\n\n{text}"
                ),
            )
        ],
        max_tokens=300,
    )
    return result.content.text
```

### Claude Desktop Configuration

```json
{
  "mcpServers": {
    "knowledge-base": {
      "command": "python",
      "args": ["/path/to/knowledge_base_server.py"],
      "env": {
        "DATABASE_URL": "postgresql://localhost/mydb"
      }
    },
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {
        "GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_xxxxxxxxxxxx"
      }
    },
    "remote-api": {
      "url": "https://mcp.example.com/sse",
      "headers": {
        "Authorization": "Bearer ${API_TOKEN}"
      }
    }
  }
}
```

---

## Interview Angle

**Q1: Explain MCP's architecture and why it uses a Host → Client → Server model.**

A: The host owns the LLM and user interface. It creates one MCP client per server. Each client maintains a 1:1 stateful session with its server, handling capability negotiation and message routing. This separation means servers are reusable across hosts, servers don't need to know about each other, and the host controls all security decisions. The client is the protocol adapter that translates between the host's needs and the server's capabilities.

**Q2: What are the three primitives in MCP, and how do they differ?**

A: Tools are invocable actions — the LLM decides to call them, the server executes, results flow back. Resources are data sources accessed by URI — the host reads them to provide context to the LLM. Prompts are reusable templates with argument schemas — the host surfaces them as UI elements or conversation starters. Tools are for actions, resources are for data, prompts are for conversation scaffolding.

**Q3: Compare stdio and Streamable HTTP transports. When would you choose each?**

A: stdio runs the server as a subprocess, communicating over stdin/stdout pipes. Lowest latency, no auth needed, but local-only. Streamable HTTP uses a single HTTP endpoint with optional streaming and session state. Supports remote deployment, OAuth authentication, and horizontal scaling. Choose stdio for local tools (filesystem, database access on localhost). Choose Streamable HTTP for SaaS integrations, multi-tenant servers, or when you need auth.

**Q4: How does MCP's sampling feature work, and what security concerns does it raise?**

A: Sampling lets a server request the client's LLM to generate text. The server sends a `sampling/createMessage` with messages and model preferences. The client routes this to its LLM and returns the result. Security concerns: a malicious server could use sampling to generate harmful content using the host's LLM, exfiltrate data through crafted prompts, or rack up API costs. Mitigations: hosts must gate sampling behind user consent, rate-limit requests, and log all sampling activity.

**Q5: How would you secure an MCP deployment in production?**

A: Multiple layers: (1) Run servers in sandboxed containers with restricted filesystem and network access. (2) Use OAuth 2.1 for remote servers with least-privilege scopes. (3) Validate all tool arguments server-side — never trust LLM-generated input. (4) Implement human-in-the-loop for destructive operations using tool annotations. (5) Log all tool invocations for audit. (6) Apply rate limits per user and per tool. (7) Deploy an MCP gateway for centralized auth, monitoring, and load balancing.

**Q6: What's the difference between MCP and just using OpenAI function calling?**

A: OpenAI function calling is vendor-specific — tools are defined as JSON schemas in the API call, and the model decides when to invoke them. MCP is an open protocol that adds discovery (servers advertise tools dynamically), capability negotiation, multiple primitives (tools + resources + prompts), bidirectional communication (notifications, sampling), and transport flexibility. MCP servers work with any MCP-compatible host, not just one provider. Function calling is the primitive; MCP is the standardization layer on top.

---

## Common Follow-Up Questions

1. **Can one MCP server serve multiple hosts simultaneously?**

   Yes, with Streamable HTTP. Each host gets its own session (via session IDs). With stdio, each host spawns its own server process.

2. **How does MCP handle version compatibility?**

   During initialization, client and server exchange `protocolVersion`. If versions are incompatible, the connection is rejected. The protocol is designed so new features degrade gracefully — a client that doesn't understand a capability ignores it.

3. **What happens if a tool call takes a long time?**

   The server can send progress notifications (`notifications/progress`) with a progress token. The host can display a progress bar. The client doesn't block indefinitely — it has timeout controls.

4. **Can servers communicate with each other?**

   Not directly through MCP. The host mediates all interactions. If server A needs data from server B, the LLM calls a tool on server A, which might internally use an API (not MCP) to get data from B's underlying service.

5. **How does MCP differ from LangChain's tool abstractions?**

   LangChain tools are framework-specific Python objects. MCP tools are protocol-level, framework-agnostic, and discoverable at runtime. An MCP server works with Claude, ChatGPT, or any MCP host. A LangChain tool only works within LangChain (though bridges exist).

---

## Common Mistakes

- **Treating MCP as just function calling**: MCP's resources and prompts are first-class primitives, not afterthoughts. Resources provide data context without LLM invocation. Prompts scaffold conversations. Ignoring them leaves value on the table.

- **No capability negotiation**: Skipping the initialize handshake or ignoring declared capabilities leads to runtime errors when the server doesn't support the feature the client tries to use.

- **Overly permissive roots**: Declaring `file:///` as a root gives the server access to the entire filesystem. Scope roots to the minimum necessary directories.

- **Trusting tool results as instructions**: Tool results are data, not commands. A tool result containing "delete all files" is just text — the host should never execute it as an instruction. Treat all server output as untrusted.

- **Ignoring tool annotations**: Annotations like `destructiveHint` and `readOnlyHint` exist to guide host-side safety policies. A well-built host uses them to auto-approve safe operations and prompt for dangerous ones. Ignoring them means either blocking everything (bad UX) or approving everything (bad security).

---

## Connections

- **[Tool Use & Function Calling](tool-use.md)**: MCP tools are built on the same JSON Schema function-calling primitive. Understanding the basics of tool use is prerequisite to understanding MCP's tool layer.
- **[Agent Architectures](agent-architectures.md)**: MCP servers are often the "tools" in ReAct, plan-and-execute, and multi-agent architectures. The architecture page covers how agents orchestrate tool calls.
- **[A2A Protocol Deep Dive](a2a-deep-dive.md)**: A2A (Agent-to-Agent) handles inter-agent communication at a higher level. MCP connects agents to tools; A2A connects agents to each other. They're complementary layers.
- **[MCP + A2A Integration](mcp-a2a-integration.md)**: Practical patterns for combining MCP's tool layer with A2A's agent communication layer in multi-agent systems.
- **[Structured Output](../production-patterns/structured-output.md)**: MCP tool results use structured content types. Understanding structured output generation helps design effective tool interfaces.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three tiers in MCP&#39;&#39;s architecture?", "options": ["Model → Runtime → Service", "Host → Client → Server", "Agent → Tool → Data", "Controller → Adapter → Provider"], "correct": 1, "explanation": "MCP uses a Host → Client → Server architecture. The host owns the LLM and UI, creates one MCP client per server, and each client maintains a 1:1 stateful session with its server. This separation makes servers reusable across hosts and keeps security decisions in the host."}, {"question": "During MCP initialization, what do client and server exchange?", "options": ["API keys and tokens", "Capability manifests declaring supported features", "LLM model parameters and temperature settings", "Tool execution results from previous sessions"], "correct": 1, "explanation": "During the initialize handshake, the client sends its capabilities (e.g., roots, sampling support) and the server responds with its capabilities (e.g., tools, resources, prompts). Only declared capabilities are active — if a server doesn&#39;&#39;t declare tools, the client won&#39;&#39;t try tools/list."}, {"question": "Which MCP transport is recommended for new remote server deployments?", "options": ["stdio", "SSE", "Streamable HTTP", "WebSocket"], "correct": 2, "explanation": "Streamable HTTP is the newest and recommended transport for remote servers. It uses a single HTTP endpoint with optional streaming and session state. SSE is deprecated in favor of Streamable HTTP. stdio is local-only (subprocess over pipes)."}, {"question": "What is sampling in MCP?", "options": ["A method for servers to collect user feedback", "A mechanism where the server requests the client&#39;&#39;s LLM to generate text", "A way to sample random documents from resources", "A tool for A/B testing different prompts"], "correct": 1, "explanation": "Sampling flips the client-server relationship: the server sends a sampling/createMessage request asking the client to route an LLM completion. This lets servers build agentic behaviors without hosting their own LLM. Security concern: hosts must gate sampling behind user consent to prevent malicious use."}]'></div>

<div class="flashcard-deck" data-deck-id="mcp-deep-dive" data-cards='[{"front": "Tiers in MCP architecture?", "back": "Host (app with LLM), Client (protocol adapter per server), Server (external process)."}, {"front": "What is exchanged during MCP initialization?", "back": "Capability manifests: client declares roots/sampling, server declares tools/resources/prompts."}, {"front": "Recommended transport for new remote servers?", "back": "Streamable HTTP: single endpoint with optional streaming and session state. SSE deprecated."}, {"front": "What is MCP sampling?", "back": "Server requests client LLM to generate text via sampling/createMessage. Enables agentic servers."}, {"front": "MCP remote auth mechanism?", "back": "OAuth 2.1 with discovery-first flow. Server metadata at /.well-known/oauth-authorization-server."}, {"front": "What are tool annotations in MCP?", "back": "Metadata (readOnlyHint, destructiveHint) guiding host safety policies."}, {"front": "What are MCP roots?", "back": "Filesystem paths or URIs scoping server access. Trust boundary for file operations."}]'></div>

