# MCP & A2A Protocols — Deep Coverage Implementation Plan

> **Purpose:** The existing plans include MCP & A2A as a single combined page (`docs/genai/agentic-systems/mcp-a2a-protocols.md`, 380 lines). For 2025+ interviews — especially at Anthropic, Google, and companies building agent platforms — both protocols are deep enough to warrant standalone deep-dive pages, a dedicated system design case study, and from-scratch coding exercises. This plan expands coverage from 1 combined page to 6 new pages + 1 refactored page across 3 sections of the site.
>
> **Estimated new pages:** 6 new + 1 refactored + nav/cross-reference updates
> **Dependencies:** Phase 0 and Phase 1 of the initial plan must be complete. The GenAI deep-dive plan's G1 (LLM Internals) and G5 (Production Patterns) provide useful cross-references but are not blocking.

---

## Gap Analysis: What's Missing

| Area | Current Coverage | What's Missing |
|---|---|---|
| MCP protocol | Combined intro page (~180 lines on MCP): architecture diagram, basic server/client code, 3 interview Q&As | Advanced patterns (Sampling, Roots, Elicitation, Completion), OAuth 2.1 for remote servers, transport deep-dive (stdio vs SSE vs Streamable HTTP), server ecosystem, security model, production deployment patterns (gateways, registries, multi-tenant), performance tuning |
| A2A protocol | Combined intro page (~150 lines on A2A): Agent Card example, task lifecycle diagram, basic client code | Enterprise agent discovery (registries, marketplaces), cross-org trust/auth (mTLS, OAuth), multi-party task delegation chains, streaming patterns (SSE + push notifications with JWKS), Message/Part model deep-dive, error handling patterns, comparison with alternatives |
| MCP + A2A integration | "They're complementary" one-liner in interview section | Full agent interoperability stack, integration patterns (gateway agent, agent mesh, hierarchical with protocols, MCP-over-A2A bridge), reference architecture, decision framework, cross-cutting concerns (unified auth, distributed tracing, cost attribution) |
| System design | Brief MCP/A2A mentions in `multi-agent-orchestration-system.md` | No dedicated case study for designing an MCP/A2A-based agent platform |
| Coding exercises | Zero | No from-scratch implementation of MCP server or A2A server |

---

## Phase MA-0 — Placeholder Files & Navigation

> **Goal:** Create all new files and wire up `mkdocs.yml` navigation before writing content.

### MA-0.1 — Create Placeholder Files & Update Nav

**Task:** Create 6 new placeholder `.md` files across 3 directories. Update `mkdocs.yml` to include them in the appropriate nav sections.

**Input:** Current `mkdocs.yml`, current directory structure.

**Output:**

New files to create:
```
docs/genai/agentic-systems/
├── mcp-deep-dive.md              # NEW
├── a2a-deep-dive.md              # NEW
├── mcp-a2a-integration.md        # NEW
├── mcp-a2a-protocols.md          # EXISTS (will be refactored in MA-3.1)
├── tool-use.md                   # EXISTS
├── agent-architectures.md        # EXISTS
├── multi-agent-orchestration.md  # EXISTS
└── memory-and-state.md           # EXISTS

docs/ml-system-design/genai-production-systems/
├── agent-interoperability-platform.md  # NEW
└── ... (existing files)

docs/coding/genai-from-scratch/
├── mcp-server.md                 # NEW
├── a2a-server.md                 # NEW
└── ... (existing files)
```

**Nav updates in `mkdocs.yml`:**

Under `Agentic Systems:` (after `mcp-a2a-protocols.md`):
```yaml
- genai/agentic-systems/mcp-deep-dive.md
- genai/agentic-systems/a2a-deep-dive.md
- genai/agentic-systems/mcp-a2a-integration.md
```

Under `GenAI Production Systems:` (after existing entries):
```yaml
- ml-system-design/genai-production-systems/agent-interoperability-platform.md
```

Under `GenAI from Scratch:` (after existing entries):
```yaml
- coding/genai-from-scratch/mcp-server.md
- coding/genai-from-scratch/a2a-server.md
```

**Acceptance Criteria:**
- `mkdocs serve` shows all 6 new pages in the sidebar under their respective sections
- All nav links resolve (no broken entries)
- Each placeholder page renders with its title

**Dependencies:** Phase 0 (0.1, 0.3) of initial plan complete.

---

## Phase MA-1 — Concept Deep-Dives (3 pages)

> **Goal:** Create three comprehensive concept pages that cover MCP, A2A, and their integration in interview-ready depth.

### MA-1.1 — MCP Protocol Deep Dive

**Task:** Fill in `docs/genai/agentic-systems/mcp-deep-dive.md` using the concept template.

**Input:** Concept template (`docs/_templates/concept-template.md`), contributing guide (`docs/contributing.md`), existing `mcp-a2a-protocols.md` for baseline.

**Content requirements:**

**TL;DR:** MCP is Anthropic's open standard for connecting LLMs to external tools, data, and prompts. One-sentence positioning for interviews.

**Intuition:** Extend the USB-C analogy deeper — before MCP every tool integration was bespoke; MCP gives a universal interface with capability negotiation.

**Architecture in depth:**
- Host → Client → Server model explained with Mermaid diagram
- Capability negotiation: client declares what it supports (sampling, roots), server declares what it offers (tools, resources, prompts)
- Connection lifecycle: initialize → initialized → steady state → shutdown
- One client can connect to many servers; one host manages one or more clients

**Three primitives deep dive:**
- **Tools**: JSON Schema definition, tool annotations (`readOnlyHint`, `destructiveHint`, `openWorldHint`), dynamic tool lists (server can change available tools at runtime), tool result content types (text, image, embedded resource)
- **Resources**: URI-based data access, resource templates (parameterized URIs), subscriptions (client subscribes to resource changes), resource change notifications
- **Prompts**: Reusable prompt templates with argument schemas, multi-step prompt workflows, prompt discovery

**Transport protocols (comparison table + when to use each):**
- **stdio**: Server as subprocess, JSON-RPC over stdin/stdout. Best for local tools. Lowest latency. No auth needed.
- **SSE (Server-Sent Events)**: Server as HTTP service. Client connects via SSE for server→client messages, uses HTTP POST for client→server. Supports remote servers. Deprecated in favor of Streamable HTTP but still widely used.
- **Streamable HTTP**: Newest transport. Stateful HTTP with streaming. Single endpoint. Supports both stateless (request/response) and stateful (session-based) interactions. The recommended transport for new remote servers.

**Advanced MCP features:**
- **Sampling**: Server requests the client's LLM to generate text. Enables agentic MCP servers that can reason. Flow: server sends `sampling/createMessage` → client routes to LLM → returns completion. Human-in-the-loop: client can modify/reject the sampling request.
- **Roots**: Filesystem scoping. Client tells server which directories/URIs are in scope. Server should only access within these roots.
- **Elicitation**: Server requests structured input from the user mid-execution. Schema-driven (JSON Schema for the requested data). Client presents UI to the user.
- **Logging**: Server sends structured log messages to client (debug, info, warning, error). Uses `notifications/message`.
- **Completion**: Argument autocompletion for prompts and resource URIs. Enables IDE-like discovery.

**Authentication:**
- OAuth 2.1 for remote MCP servers (Streamable HTTP transport)
- Authorization flow: client discovers server's auth metadata → user authorizes → client obtains token → token sent with requests
- Token refresh, revocation
- When to use API keys vs OAuth (internal tools vs third-party servers)

**MCP server ecosystem:**
- Popular community servers: filesystem, GitHub, Slack, PostgreSQL, Brave Search, Puppeteer, Google Drive, Sentry
- How to evaluate server quality: schema completeness, error handling, security posture, maintenance status
- Building vs using existing servers: decision framework

**Security model:**
- Trust boundaries: host trusts client, client decides how much to trust each server
- Permission scoping: user approves tool calls (human-in-the-loop by default in most hosts)
- Input validation: servers must validate all arguments; never trust client-provided data blindly
- Sandboxing: run servers with least-privilege (no network access for filesystem servers, read-only where possible)
- Risks: prompt injection via tool results (a malicious server can inject instructions into the LLM context), data exfiltration, privilege escalation

**Production patterns:**
- MCP gateway: single client managing connections to many servers, routing tool calls
- Multi-tenant MCP servers: serving multiple users with isolated state
- Server health monitoring: connection health checks, restart policies
- MCP registries: centralized catalogs of available MCP servers for discoverability

**Comparison table:** MCP vs custom function calling vs OpenAPI/Swagger — feature comparison, when to use each

**Code Implementation:**
- Full working MCP server with tools + resources (Python, using `mcp` SDK)
- MCP client integration showing tool discovery and invocation
- Example of an MCP server using Sampling (server asks LLM for help)
- Configuration example showing how to register MCP servers in a host (e.g., Claude Desktop config JSON)

**Interview Angle:**
- "What is MCP and why does it matter for the AI ecosystem?"
- "Design an MCP server for a company's internal knowledge base"
- "How does MCP handle authentication for remote servers?"
- "What are the security risks of MCP and how do you mitigate them?"
- "Compare MCP to OpenAI's function calling — when would you use each?"
- "Explain MCP Sampling — when would a server need to invoke the LLM?"

**Common Mistakes:**
- Exposing too many tools without dynamic filtering
- No input validation on server side (trusting model-generated arguments)
- Using stdio for remote deployments (wrong transport choice)
- Not handling server disconnection/reconnection
- Ignoring prompt injection risks via tool results

**Connections:** Link to tool-use.md, agent-architectures.md, a2a-deep-dive.md, mcp-a2a-integration.md, production-patterns/structured-output.md

**Knowledge Check:** 5-question quiz using existing quiz widget format

**Acceptance Criteria:**
- All Mermaid diagrams render correctly
- All code blocks are syntactically valid Python
- Cross-links resolve to existing pages
- Page follows concept template structure

**Dependencies:** MA-0.1

---

### MA-1.2 — A2A Protocol Deep Dive

**Task:** Fill in `docs/genai/agentic-systems/a2a-deep-dive.md` using the concept template.

**Input:** Concept template, contributing guide, existing `mcp-a2a-protocols.md` for baseline.

**Content requirements:**

**TL;DR:** A2A is Google's open standard for agent-to-agent communication. It lets independently deployed agents discover each other, negotiate capabilities, delegate tasks, and exchange results — the HTTP of the agent world.

**Intuition:** Extend the HTTP analogy deeper — before A2A, inter-agent communication was framework-specific (LangGraph agents can't talk to CrewAI agents). A2A is the interoperability layer.

**Architecture in depth:**
- Client Agent ↔ Remote Agent model (Mermaid diagram)
- JSON-RPC 2.0 over HTTP as the wire protocol
- Stateless (each request is independent) with optional stateful sessions via task IDs
- Why HTTP + JSON-RPC: ubiquitous, firewall-friendly, existing tooling

**Agent Cards deep dive:**
- JSON document published at `/.well-known/agent.json`
- Full schema: name, description, url, version, documentationUrl, provider
- Capabilities object: streaming (boolean), pushNotifications (boolean), stateTransitionHistory (boolean)
- Skills array: id, name, description, tags, examples — how to define granular capabilities
- Authentication object: schemes (bearer, apiKey, oauth2), credentials format
- Versioning: how to evolve Agent Cards without breaking clients
- Discovery patterns: well-known URL, centralized registry, DNS-based discovery

**Task lifecycle management (detailed state machine):**
```
submitted → working → completed
                   → failed
                   → canceled
         → input-required → (user provides input) → working
```
- State transitions: which transitions are valid, who triggers them
- Idempotency: re-sending `tasks/send` with same task ID resumes the task
- Task history: `stateTransitionHistory` capability — server maintains full state history
- Task metadata: creation time, last update, context window

**Communication patterns:**
- **Synchronous (`tasks/send`)**: Send message, get final response. Simple but blocks until completion.
- **Streaming (`tasks/sendSubscribe`)**: Send message, receive SSE stream of status updates and artifacts. Each SSE event is a JSON-RPC notification (TaskStatusUpdateEvent, TaskArtifactUpdateEvent). Best for real-time UX.
- **Push notifications**: For long-running tasks. Client registers a webhook URL. Server sends POST notifications to the webhook when task state changes. Verification via JWKS (JSON Web Key Set) — server signs notifications, client verifies signature.

**Message & Part model:**
- Messages: role (user/agent), parts array, metadata
- TextPart: `{"type": "text", "text": "..."}`
- FilePart: `{"type": "file", "file": {"name": "...", "mimeType": "...", "bytes": "base64..."}}` or URI reference
- DataPart: `{"type": "data", "data": {...}}` — structured JSON for programmatic consumption
- Multi-part messages: combining text + files + data in a single message

**Artifacts:**
- Named outputs produced by the agent
- Streaming artifacts: `append: true` (add to existing artifact) vs `append: false` (replace)
- Multiple artifacts per task (e.g., code + tests + documentation)
- Artifact metadata: name, description, mimeType

**Enterprise patterns:**
- Agent registries/marketplaces: centralized discovery service, skill-based search, capability matching, versioned deployments, agent health monitoring
- Cross-org trust: mutual TLS, OAuth 2.0 scopes for inter-organization access, API key rotation policies, trust domains
- Multi-party delegation chains: Agent A delegates to Agent B, which delegates to Agent C. Context forwarding, cost attribution, provenance tracking. Handling delegation depth limits.
- SLA management: timeout negotiation via Agent Card capabilities, quality-of-service tiers, rate limiting

**Error handling:**
- JSON-RPC error responses: standard error codes (-32700 Parse error, -32600 Invalid request, etc.) + custom application errors
- Partial results: returning artifacts even when task fails
- Graceful degradation: fallback when a remote agent is unavailable
- Task cancellation: `tasks/cancel` method, cleanup responsibilities

**A2A vs alternatives (comparison table):**
- Direct REST API integration: simpler but no discovery, no standardized lifecycle
- Message queues (Kafka, RabbitMQ): async but no real-time streaming, no Agent Card discovery
- gRPC: faster but requires proto definitions, no built-in discovery
- A2A adds value when: agents are independently deployed, cross-org, or need capability negotiation

**Code Implementation:**
- A2A server using FastAPI: Agent Card endpoint, `tasks/send` handler, `tasks/get` handler, SSE streaming for `tasks/sendSubscribe`
- Task state machine implementation
- A2A client: discovery, task submission, SSE consumption
- Push notification handler with JWKS verification

**Interview Angle:**
- "How does A2A handle long-running tasks across organizational boundaries?"
- "Design an agent marketplace using A2A protocol"
- "Compare A2A to direct REST APIs for inter-agent communication — when does A2A add value?"
- "How does A2A ensure security when agents from different organizations communicate?"
- "Explain the A2A task lifecycle — what happens when a task needs human input?"

**Common Mistakes:**
- Not serving Agent Card at `/.well-known/agent.json` (breaks discovery)
- Missing capability negotiation (assuming all agents support streaming)
- No task timeout handling (tasks stuck in `working` state forever)
- Ignoring push notification verification (JWKS) — accepting unverified webhooks
- Monolithic skill definitions (one giant skill instead of granular skills)

**Connections:** Link to multi-agent-orchestration.md, agent-architectures.md, mcp-deep-dive.md, mcp-a2a-integration.md, production-patterns/streaming-architecture.md

**Knowledge Check:** 5-question quiz

**Acceptance Criteria:** Same as MA-1.1

**Dependencies:** MA-0.1. Can be done in parallel with MA-1.1.

---

### MA-1.3 — MCP + A2A Integration Patterns

**Task:** Fill in `docs/genai/agentic-systems/mcp-a2a-integration.md` using the concept template.

**Input:** Concept template, contributing guide, the two deep-dive pages (MA-1.1, MA-1.2) for cross-references.

**Content requirements:**

**TL;DR:** MCP and A2A operate at different layers of the agent stack — MCP connects agents to tools, A2A connects agents to agents. Together they form the interoperability foundation for enterprise agent platforms. This page covers how to compose them.

**Intuition:** Think of a company as a city. MCP is the internal road system (each building connects to power, water, internet — tools). A2A is the highway system connecting cities (agents in different organizations communicate). You need both for a functioning region.

**The agent interoperability stack (Mermaid diagram):**
```
┌─────────────────────────────────────┐
│  A2A (Inter-Agent Communication)    │  ← Agent-to-agent
├─────────────────────────────────────┤
│  Agent Framework (LangGraph, etc.)  │  ← Orchestration logic
├─────────────────────────────────────┤
│  MCP (Agent-to-Tool Communication)  │  ← Tool access
├─────────────────────────────────────┤
│  LLM (Reasoning Engine)            │  ← Model layer
└─────────────────────────────────────┘
```

**Integration patterns (each with Mermaid diagram + code sketch):**

- **Pattern 1 — Gateway Agent**: Single agent exposes A2A externally and uses MCP internally for tools. External agents delegate tasks via A2A; the gateway fulfills them using its MCP tool connections. *Use case*: Department-level agent that handles all external requests and internally dispatches to databases, APIs, etc.

- **Pattern 2 — Agent Mesh**: Multiple agents, each with their own MCP tool connections, communicating via A2A in a peer-to-peer fashion. No central orchestrator. *Use case*: Cross-functional team of specialist agents (research, code, write) that collaborate ad-hoc.

- **Pattern 3 — Hierarchical with Protocols**: Supervisor agent uses A2A to delegate to remote specialist agents (which may be in different orgs/teams). Each specialist uses MCP for its own tools. *Use case*: Enterprise platform where teams own their own agents.

- **Pattern 4 — MCP-over-A2A Bridge**: Wrapping an MCP server's tools as an A2A agent, so tools are discoverable by agents that only speak A2A. The bridge translates A2A task requests into MCP tool calls and returns results. *Use case*: Making legacy tool integrations accessible to an A2A-based ecosystem.

**Reference architecture — Enterprise Agent Platform (full Mermaid diagram):**
- Agent Registry (stores A2A Agent Cards, supports search/discovery)
- Tool Registry (catalogs MCP servers, tracks health)
- Auth Service (OAuth 2.1 for both MCP and A2A, unified identity)
- API Gateway (rate limiting, routing, protocol detection — MCP vs A2A)
- Observability (unified tracing across A2A hops and MCP tool calls)
- Cost Attribution (tracking token/compute costs across agent delegation chains)

**Decision framework (table):**

| Scenario | Use MCP | Use A2A | Use Both |
|----------|---------|---------|----------|
| Agent needs database access | Yes | No | — |
| Two agents on same team collaborate | Maybe | Yes | Maybe |
| Cross-org agent delegation | No | Yes | Yes |
| Exposing tools to any agent | Yes | — | Maybe |
| Building agent marketplace | — | Yes | Yes |
| Single agent with tools | Yes | No | — |

**Cross-cutting concerns:**
- Unified auth: single OAuth provider for both protocols, scoped tokens
- Distributed tracing: trace ID propagation across A2A task delegations and MCP tool calls, OpenTelemetry integration
- Error propagation: how errors in MCP tool calls surface through A2A task results
- Context window management: summarizing context when passing across agent boundaries (handoff context compression)
- Cost attribution: tracking which agent/tool consumed tokens, allocating costs across delegation chains

**Code Implementation:**
- Complete example: Agent that receives an A2A task, uses MCP to query a database, and returns structured results
- Bridge implementation: MCP server → A2A agent adapter
- Distributed tracing setup across both protocols

**Interview Angle:**
- "Design a system where agents from different organizations collaborate on a task"
- "How do you trace a request that crosses MCP and A2A boundaries?"
- "When would you expose a capability via MCP (as a tool) vs A2A (as an agent)?"
- "Explain the agent interoperability stack — where does each protocol fit?"
- "How do you handle auth when an A2A agent delegates to another agent that uses MCP tools?"

**Common Mistakes:**
- Using A2A for simple tool calls (MCP is simpler and lower-latency for direct tool access)
- Using MCP for inter-agent communication (MCP is for tools, not peers)
- No unified auth across protocols (separate token systems create security gaps)
- Missing distributed tracing (can't debug failures that span protocol boundaries)
- Over-engineering with both protocols when one suffices

**Connections:** Link to mcp-deep-dive.md, a2a-deep-dive.md, tool-use.md, multi-agent-orchestration.md, agent-architectures.md, production-patterns/llm-observability.md

**Knowledge Check:** 5-question quiz

**Acceptance Criteria:** Same as MA-1.1

**Dependencies:** MA-1.1 and MA-1.2 (for cross-references, but content can be authored in parallel if links are added later).

---

## Phase MA-2 — System Design Case Study (1 page)

> **Goal:** Create a full system design case study for designing an agent interoperability platform using MCP and A2A.

### MA-2.1 — Design an Agent Interoperability Platform

**Task:** Fill in `docs/ml-system-design/genai-production-systems/agent-interoperability-platform.md` using the system design template.

**Input:** System design template (`docs/_templates/system-design-template.md`), concept deep-dives from Phase MA-1, existing system design case studies for style reference.

**Problem Statement:** "Design an enterprise platform where teams can build, register, and deploy AI agents that discover each other's capabilities and collaborate on complex tasks — using standardized protocols for tool access (MCP) and inter-agent communication (A2A)."

**Content requirements (following system design template):**

**Clarifying Questions to Ask:**
- How many agents will be registered? (10s vs 1000s)
- Cross-organization or internal only?
- Latency requirements? (real-time chat vs batch processing)
- What's the trust model? (all agents trusted vs zero-trust)
- Do agents need to handle multi-turn conversations?
- What's the cost budget per task?

**High-Level Architecture:** Full Mermaid diagram showing:
- Client applications (chat UI, API consumers, other platforms)
- API Gateway (auth, rate limiting, protocol routing)
- Agent Registry Service (A2A Agent Card CRUD, search, discovery)
- Tool Registry Service (MCP server catalog, health checks, permissions)
- Orchestration Engine (task decomposition, agent selection, delegation routing)
- Execution Layer (agent runtime, MCP client connections, A2A client)
- Observability Stack (tracing, logging, cost tracking)
- Data Layer (PostgreSQL for metadata, Redis for session state, S3 for artifacts)

**Step 1 — Problem Formulation:**
- Platform vs application: this is a platform that enables agent building, not a single agent
- Protocol-first design: standardize on MCP + A2A rather than custom integrations
- Multi-tenancy: each team owns their agents and tools, platform provides infrastructure
- Capability model: skills and tools as the unit of functionality

**Step 2 — Data:**
- Agent Registry: Agent Cards (JSON), skill definitions, deployment metadata, health status, usage stats
- Tool Registry: MCP server configs, tool schemas, access policies, connection health
- Task Store: task state, messages, artifacts, audit trail
- Observability: traces, logs, cost records

**Step 3 — Core Components (detailed design for each):**

*Agent Registry Service:*
- A2A Agent Card CRUD operations
- Skill-based search (embedding-based similarity + keyword match)
- Agent versioning (multiple versions of same agent, canary deployments)
- Health monitoring (periodic Agent Card fetch, liveness probes)
- Access control (who can discover/invoke which agents)

*Tool Registry Service:*
- MCP server catalog (connection configs, transport types)
- Automated tool discovery (connect to server, list tools, store schemas)
- Permission management (which agents can use which tools)
- Health checks (periodic connection test, tool call health probe)

*Gateway Service:*
- Protocol detection: route MCP requests to Tool Registry, A2A requests to Agent Registry
- Authentication: OAuth 2.1 for both protocols, unified identity provider
- Rate limiting: per-agent, per-team, per-tool limits
- Request logging: full request/response capture for compliance and debugging

*Orchestration Engine:*
- Task decomposition: break complex tasks into sub-tasks (using LLM planner)
- Agent selection: match sub-tasks to agents by skill (registry search)
- Delegation routing: invoke selected agents via A2A protocol
- Result aggregation: combine outputs from multiple agents
- Fallback handling: retry failed sub-tasks, try alternative agents, escalate to human

*Observability Stack:*
- Distributed tracing: trace ID propagation across A2A and MCP boundaries
- Cost tracking: per-agent, per-tool, per-task cost attribution (tokens, API calls, compute)
- Dashboards: agent utilization, tool call frequency, error rates, p50/p95/p99 latencies
- Alerting: cost anomalies, agent failures, tool degradation

**Step 4 — Serving & Inference:**
- Latency budgets: agent discovery <100ms, tool call <2s, full task completion <30s (simple) / <5min (complex)
- Concurrent sessions: 10K+ concurrent tasks, each potentially involving multiple agent interactions
- Caching: Agent Card caching (TTL 5min), tool schema caching, prefix caching for common system prompts
- Session management: Redis for active task state, PostgreSQL for completed task history

**Step 5 — Evaluation & Iteration:**
- Platform metrics: task success rate, agent utilization rate, cost per task, p99 latency
- Agent quality: per-agent success rate, user satisfaction, skill coverage
- Tool reliability: per-tool call success rate, latency distribution, error types
- A/B testing: canary deployments of new agent versions, comparing success rates

**Step 6 — Edge Cases & Scale:**
- Agent unavailability: retry with exponential backoff, fallback to alternative agents, circuit breaker
- Circular delegation: Agent A → Agent B → Agent A. Detect via delegation chain tracking, max depth limit
- Cost explosion: budget caps at task/agent/team level, auto-terminate tasks exceeding budget
- Data leakage across trust boundaries: scoped tokens, tenant isolation, PII redaction at protocol boundaries
- Schema evolution: handling Agent Card/tool schema changes without breaking existing integrations

**Common Mistakes:**
- Over-centralizing: making the orchestrator a bottleneck instead of enabling peer-to-peer
- No cost governance: agents calling agents calling tools without budget tracking
- Tight coupling to specific LLM providers: the platform should be model-agnostic
- Ignoring cold start: first-time agent discovery and tool connection setup latency

**30-Minute Walkthrough Outline:**
- Minutes 0-3: Clarify requirements, sketch scope
- Minutes 3-8: Draw high-level architecture, explain protocol choices (MCP for tools, A2A for agents)
- Minutes 8-15: Deep dive into Agent Registry + Tool Registry + Gateway
- Minutes 15-22: Orchestration engine, task lifecycle, failure handling
- Minutes 22-27: Observability, cost attribution, security
- Minutes 27-30: Edge cases, scaling, what you'd build next

**Knowledge Check:** 5-question quiz

**Acceptance Criteria:**
- Full Mermaid architecture diagram renders
- Follows system design template structure
- Includes specific scale numbers (QPS, latency, data volumes)
- 30-minute walkthrough outline is complete

**Dependencies:** MA-0.1. Benefits from MA-1.1, MA-1.2, MA-1.3 being done first (for cross-references), but content can be authored independently.

---

## Phase MA-3 — Coding Exercises (2 pages) + Refactored Overview (1 page)

> **Goal:** Add from-scratch coding exercises for both protocols, and refactor the existing combined page into a concise overview that links to the deep dives.

### MA-3.1 — Implement an MCP Server from Scratch

**Task:** Fill in `docs/coding/genai-from-scratch/mcp-server.md`.

**Input:** Existing implement-from-scratch pages for style reference (e.g., `docs/coding/genai-from-scratch/bpe-tokenizer.md`). MCP deep dive (MA-1.1) for protocol details.

**Content requirements:**

**Problem statement:** "Implement a minimal MCP server in Python that supports tool listing and tool execution over stdio transport — no MCP SDK allowed."

**What to implement (clean Python, no external MCP libraries):**

1. **JSON-RPC 2.0 message parser**: Read JSON messages from stdin, parse into Request (has `id`) vs Notification (no `id`)
2. **Capability negotiation**: Handle `initialize` request (receive client capabilities, return server capabilities including tools support), handle `initialized` notification (ack)
3. **Tool registration**: A decorator-based system for registering tools with name, description, and JSON Schema for parameters
4. **Tool listing**: Handle `tools/list` request — return all registered tools with their schemas
5. **Tool execution**: Handle `tools/call` request — dispatch to the correct tool function, validate arguments against schema, return results
6. **Error handling**: Return proper JSON-RPC error responses for: method not found (-32601), invalid params (-32602), tool execution error (-32000)
7. **Main loop**: Read from stdin line-by-line, parse JSON, dispatch to handlers, write JSON responses to stdout

**Step-by-step explanation:** Walk through each code block explaining the JSON-RPC protocol, how MCP layers on top, and what the stdio transport looks like at the wire level.

**Test the implementation:** Show how to test by piping JSON messages via stdin and verifying stdout responses:
```bash
echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}' | python mcp_server.py
```

**Complexity analysis:** O(1) for message dispatch (dict lookup), O(T) for tool listing where T = number of registered tools, O(1) for tool execution (dict lookup + function call).

**"What the interviewer is testing":**
- Understanding of JSON-RPC 2.0 protocol mechanics
- Protocol design and capability negotiation
- Schema validation for tool arguments
- Clean separation of transport (stdio) from protocol (JSON-RPC) from application (tools)
- Error handling at multiple levels (protocol errors vs application errors)

**Common bugs:**
- Not distinguishing requests (have `id`) from notifications (no `id`) — notifications must not receive responses
- Blocking on stdin reads (should handle one message at a time in a loop)
- Incorrect JSON-RPC error code usage
- Forgetting to flush stdout after writing responses
- Not wrapping tool execution in try/except (uncaught exceptions crash the server)
- Missing `jsonrpc: "2.0"` field in responses

**Knowledge Check:** 5-question quiz

**Acceptance Criteria:**
- All code is syntactically valid Python (no placeholder comments)
- Code can actually be run and tested via stdin/stdout
- Error handling covers all specified cases
- Follows the implement-from-scratch page style (matches bpe-tokenizer.md structure)

**Dependencies:** MA-0.1. Benefits from MA-1.1 for cross-reference.

---

### MA-3.2 — Implement an A2A Server from Scratch

**Task:** Fill in `docs/coding/genai-from-scratch/a2a-server.md`.

**Input:** Existing implement-from-scratch pages for style reference. A2A deep dive (MA-1.2) for protocol details.

**Content requirements:**

**Problem statement:** "Implement a minimal A2A-compliant agent server in Python using only the standard library's `http.server` — no A2A SDK allowed."

**What to implement:**

1. **Agent Card endpoint**: Serve a JSON Agent Card at `GET /.well-known/agent.json` with name, description, skills, and capabilities
2. **JSON-RPC dispatcher**: Parse incoming POST requests as JSON-RPC 2.0, dispatch to method handlers
3. **Task state machine**: `Task` class with states (submitted, working, completed, failed), valid transitions, history tracking
4. **`tasks/send` handler**: Accept a task with a message, process it (simulated agent logic), update state, return final result
5. **`tasks/get` handler**: Return current task state and any artifacts
6. **SSE streaming for `tasks/sendSubscribe`**: Return Server-Sent Events stream with `TaskStatusUpdateEvent` and `TaskArtifactUpdateEvent` as the task progresses
7. **In-memory task store**: Dict-based storage for tasks by ID

**Step-by-step explanation:** Walk through the HTTP server setup, JSON-RPC routing, task state machine transitions, and SSE streaming protocol (setting correct headers, formatting events).

**SSE implementation detail:** Explain the SSE wire format:
```
event: TaskStatusUpdateEvent
data: {"jsonrpc":"2.0","method":"tasks/statusUpdate","params":{...}}

event: TaskArtifactUpdateEvent
data: {"jsonrpc":"2.0","method":"tasks/artifactUpdate","params":{...}}
```

**Test the implementation:** Show curl commands to test each endpoint:
```bash
# Discover agent
curl http://localhost:8000/.well-known/agent.json

# Send a task
curl -X POST http://localhost:8000/a2a -d '{"jsonrpc":"2.0","id":"1","method":"tasks/send","params":{...}}'

# Stream a task
curl -N http://localhost:8000/a2a -d '{"jsonrpc":"2.0","id":"2","method":"tasks/sendSubscribe","params":{...}}'
```

**Complexity analysis:** O(1) for task operations (dict lookup), O(N) for task store where N = number of active tasks.

**"What the interviewer is testing":**
- HTTP server fundamentals (routing, headers, status codes)
- State machine design (valid transitions, error states)
- SSE protocol mechanics (event format, keep-alive, connection management)
- Concurrent task management (multiple tasks in flight)
- Protocol compliance (JSON-RPC 2.0 error handling)

**Common bugs:**
- Not setting `Content-Type: text/event-stream` and `Cache-Control: no-cache` for SSE
- Not flushing the response buffer after each SSE event (client sees nothing until connection closes)
- Task ID collisions when not using UUIDs
- Race conditions in task state transitions with concurrent requests
- Missing `\n\n` delimiter between SSE events
- Not handling the case where `tasks/send` is called with an existing task ID (should append message, not create new task)

**Knowledge Check:** 5-question quiz

**Acceptance Criteria:** Same as MA-3.1

**Dependencies:** MA-0.1. Benefits from MA-1.2 for cross-reference. Can be done in parallel with MA-3.1.

---

### MA-3.3 — Refactor Existing `mcp-a2a-protocols.md` to Overview Page

**Task:** Refactor `docs/genai/agentic-systems/mcp-a2a-protocols.md` from a combined deep-dive into a concise overview/gateway page that links to the three new deep-dive pages.

**What to keep:**
- TL;DR (the "USB-C for tools, HTTP for agents" framing is excellent)
- The USB-C and HTTP analogy (Intuition section)
- The high-level architecture diagrams (simplified — keep the overall flow, remove the detail that's now in deep-dive pages)
- Interview Angle section (keep only the high-level comparison questions: "What's the difference between MCP and A2A?", "Can you use them together?")
- The quiz (update questions to be overview-level)

**What to remove (moved to deep-dive pages):**
- Detailed MCP architecture (connection lifecycle, transport options) → now in mcp-deep-dive.md
- Detailed A2A architecture (Agent Cards, task lifecycle) → now in a2a-deep-dive.md
- Full code implementations (MCP server, MCP client, A2A client) → now in deep-dive pages
- Detailed Common Follow-Up Questions → distributed across deep-dive pages

**What to add:**
- "Where to Go Next" section with clear links:
  - "Want to go deep on MCP?" → link to mcp-deep-dive.md
  - "Want to go deep on A2A?" → link to a2a-deep-dive.md
  - "Want to see how they work together?" → link to mcp-a2a-integration.md
  - "Want to design a system using both?" → link to agent-interoperability-platform.md
  - "Want to implement them from scratch?" → link to mcp-server.md and a2a-server.md
- Quick comparison table: MCP vs A2A (what it connects, transport, discovery mechanism, key primitive, primary use case)

**Target length:** ~180-220 lines (down from 380)

**Acceptance Criteria:**
- Page reads as a concise introduction that immediately points readers to deeper content
- All links to new pages resolve
- Existing quiz updated to overview-level questions
- No content duplication with the deep-dive pages

**Dependencies:** MA-1.1, MA-1.2, MA-1.3 must be complete (so links resolve).

---

## Phase MA-4 — Cross-Reference Updates

> **Goal:** Wire the new pages into the existing content network.

### MA-4.1 — Update Existing Pages with Cross-References

**Task:** Add links to the new MCP/A2A pages in the "Connections" sections of existing pages.

**Files to update:**

1. **`docs/genai/agentic-systems/tool-use.md`** — In Connections section, add: "For a deep dive into MCP as the standardized implementation of tool use, see [MCP Deep Dive](mcp-deep-dive.md)."

2. **`docs/genai/agentic-systems/multi-agent-orchestration.md`** — In Connections section, update MCP/A2A bullet: "For inter-system agent communication, see [A2A Deep Dive](a2a-deep-dive.md). For how MCP and A2A compose, see [MCP + A2A Integration](mcp-a2a-integration.md)."

3. **`docs/genai/agentic-systems/agent-architectures.md`** — In Connections section, update MCP/A2A bullet to link to all three new pages.

4. **`docs/genai/agentic-systems/memory-and-state.md`** — In Connections section, add reference to MCP resources as an external memory/data pattern.

5. **`docs/ml-system-design/genai-production-systems/multi-agent-orchestration-system.md`** — In the MCP Protocol and A2A Protocol sections, add: "For comprehensive coverage, see [MCP Deep Dive](../../genai/agentic-systems/mcp-deep-dive.md) and [A2A Deep Dive](../../genai/agentic-systems/a2a-deep-dive.md). For a full system design focused on these protocols, see [Agent Interoperability Platform](agent-interoperability-platform.md)."

6. **`docs/genai/production-patterns/structured-output.md`** — In Connections or relevant section, add reference to MCP's structured tool schemas as a related pattern.

### MA-4.2 — Update Section Index Pages

**Task:** Update 3 index pages to mention the new content.

1. **`docs/genai/index.md`** — Add bullet about expanded MCP/A2A coverage under Agentic Systems description.

2. **`docs/coding/genai-from-scratch/index.md`** — Add MCP Server and A2A Server to the implementation list with brief descriptions.

3. **`docs/ml-system-design/genai-production-systems/index.md`** — Add Agent Interoperability Platform to the case study list.

**Dependencies:** All Phase MA-1, MA-2, MA-3 pages must be complete.

---

## Dependency Graph

```
MA-0.1 (Placeholders + Nav)
  │
  ├── MA-1.1 (MCP Deep Dive) ──────────────── depends on MA-0.1
  ├── MA-1.2 (A2A Deep Dive) ──────────────── depends on MA-0.1
  │   └── MA-1.1 and MA-1.2 are parallelizable
  │
  ├── MA-1.3 (MCP + A2A Integration) ─────── depends on MA-0.1, benefits from MA-1.1 + MA-1.2
  │
  ├── MA-2.1 (System Design Case Study) ──── depends on MA-0.1, benefits from MA-1.*
  │
  ├── MA-3.1 (MCP Server from Scratch) ───── depends on MA-0.1
  ├── MA-3.2 (A2A Server from Scratch) ───── depends on MA-0.1
  │   └── MA-3.1 and MA-3.2 are parallelizable
  │
  ├── MA-3.3 (Refactor Overview Page) ─────── depends on MA-1.1, MA-1.2, MA-1.3
  │
  └── MA-4 (Cross-References + Index) ─────── depends on all MA-1, MA-2, MA-3
```

**Parallelization opportunities:**
- MA-1.1 + MA-1.2 can be done in parallel
- MA-3.1 + MA-3.2 can be done in parallel
- MA-2.1 can be done in parallel with MA-3.1 + MA-3.2
- MA-1.3 can start once MA-1.1 and MA-1.2 drafts exist (even if not finalized)

---

## Recommended Implementation Order

For maximum efficiency and quality:

1. **MA-0.1** — Create all placeholders + nav (fast, unblocks everything)
2. **MA-1.1 + MA-1.2** — MCP deep dive + A2A deep dive (in parallel, foundational)
3. **MA-1.3** — Integration patterns (builds on both deep dives)
4. **MA-2.1 + MA-3.1 + MA-3.2** — System design + both coding exercises (in parallel, reference concept pages)
5. **MA-3.3** — Refactor overview page (needs all deep dives complete)
6. **MA-4** — Cross-reference updates (final pass, needs everything complete)

---

## Estimated Scope

| Phase | Sub-phases | New/Updated Pages | Est. Lines | Parallelizable |
|---|---|---|---|---|
| MA-0 — Placeholders + Nav | 1 | 6 placeholders + mkdocs.yml | ~50 | No |
| MA-1 — Concept Deep-Dives | 3 | 3 new concept pages | ~1,700 | MA-1.1 ∥ MA-1.2 |
| MA-2 — System Design | 1 | 1 new case study | ~450 | Yes (with MA-3) |
| MA-3 — Coding + Refactor | 3 | 2 new + 1 refactored | ~1,000 | MA-3.1 ∥ MA-3.2 |
| MA-4 — Cross-References | 2 | ~9 updated pages | ~100 | After all above |
| **Total** | **10** | **6 new + 1 refactored + ~9 updated** | **~3,300 lines** | |

Combined with existing content, the Agentic Systems section goes from 5 pages to 8 pages, with MCP/A2A coverage expanding from ~380 lines to ~2,200+ lines across concept, system design, and coding exercises.

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. This document (for MCP/A2A plan context)
2. The main `initial_plan.md` (for overall project context)
3. The specific sub-phase number and description
4. The relevant template file:
   - Concept pages: `docs/_templates/concept-template.md`
   - System design: `docs/_templates/system-design-template.md`
   - Coding exercises: reference `docs/coding/genai-from-scratch/bpe-tokenizer.md` for style
5. The contributing guide (`docs/contributing.md`)
6. The `mkdocs.yml` config file
7. The existing `mcp-a2a-protocols.md` (for baseline content and to avoid duplication)
8. Clear instruction: "Output should be a PR with only the files specified in the sub-phase"
9. Reminder: Mermaid diagrams use ` ```mermaid ` fenced code blocks
10. Reminder: Each page must have an "Interview Angle" section with concrete question-answer pairs
11. Reminder: Each page must end with a Knowledge Check quiz (5 questions, using `<div class="quiz">` widget)
12. Reminder: All code must be syntactically valid Python — no placeholder comments
