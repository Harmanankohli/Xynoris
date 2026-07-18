---
title: "Design an Agent Interoperability Platform"
tags:
  - ml-system-design
  - genai
  - agentic-systems
  - mcp
  - a2a
  - "difficulty: hard"
  - "companies: google, anthropic, amazon"
last_reviewed: 2026-07
---

# Design an Agent Interoperability Platform

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [MCP & A2A Protocols](../../genai/agentic-systems/mcp-a2a-protocols.md)
    - [Agent Architectures](../../genai/agentic-systems/agent-architectures.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Agent interoperability is like building a universal adaptor for AI agents: a Claude agent should be able to hand off a task to a GPT-4 agent or a specialized tool agent without each one needing custom plumbing for every other. The platform defines standard protocols (MCP, A2A) so agents can discover each other's capabilities, request work, and return results — the same way USB lets any device plug into any computer without custom cables.

## Problem Statement

!!! quote "Interviewer Prompt"
    "Design an enterprise platform where teams can build, register, and deploy AI agents that discover each other's capabilities and collaborate on complex tasks — using standardized protocols for tool access (MCP) and inter-agent communication (A2A)."

## Clarifying Questions to Ask

Before diving into the design, clarify these with the interviewer:

1. **Scale:** How many agents will be registered? (10s vs 1000s) How many concurrent tasks?
2. **Scope:** Cross-organization or internal only? This changes the auth model dramatically.
3. **Latency:** Real-time chat (< 2s) vs batch processing (minutes)? Streaming required?
4. **Trust model:** All agents trusted (internal) vs zero-trust (cross-org)?
5. **Multi-turn:** Do agents need to handle multi-turn conversations or single-shot tasks?
6. **Cost:** What's the cost budget per task? Who pays for agent compute?
7. **Existing infra:** Are there existing agent frameworks (LangGraph, CrewAI) already in use?

## High-Level Architecture

```mermaid
graph TB
    subgraph "Client Layer"
        UI[Chat UI]
        API[API Consumers]
        EXT[External Platforms]
    end

    subgraph "Gateway Layer"
        GW[API Gateway<br/>Auth · Rate Limit · Protocol Routing]
    end

    subgraph "Registry Layer"
        AR[Agent Registry<br/>A2A Agent Cards · Discovery · Health]
        TR[Tool Registry<br/>MCP Servers · Schemas · Permissions]
    end

    subgraph "Orchestration Layer"
        OE[Orchestration Engine<br/>Task Decomposition · Agent Selection · Routing]
        SM[Session Manager<br/>Task State · Context · History]
    end

    subgraph "Execution Layer"
        RT[Agent Runtime]
        MC[MCP Client Pool]
        AC[A2A Client Pool]
    end

    subgraph "Observability"
        OT[OpenTelemetry Collector]
        COST[Cost Tracker]
        DASH[Grafana Dashboards]
    end

    subgraph "Data Layer"
        PG[(PostgreSQL<br/>Metadata · Audit)]
        REDIS[(Redis<br/>Session State)]
        S3[(S3<br/>Artifacts)]
    end

    UI --> GW
    API --> GW
    EXT --> GW
    GW --> AR
    GW --> TR
    GW --> OE
    OE --> SM
    OE --> AR
    OE --> TR
    OE --> RT
    RT --> MC
    RT --> AC
    MC -->|MCP| T1[External MCP Servers]
    AC -->|A2A| A1[External A2A Agents]
    RT --> OT
    OE --> COST
    AR --> PG
    TR --> PG
    SM --> REDIS
    SM --> PG
    OT --> DASH
    COST --> PG
    RT --> S3

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### Platform vs Application

This is a **platform** that enables agent building — not a single agent. The key distinction:

| Concern | Single Agent | Agent Platform |
|---------|-------------|----------------|
| Scope | One task type | Any task type |
| Users | End users | Developer teams |
| Deployment | Single service | Multi-tenant infrastructure |
| Discovery | Not needed | Core feature |
| Auth | Simple | Cross-team/cross-org |

### Protocol-First Design

Standardize on two protocols rather than building custom integrations:

- **MCP (Model Context Protocol):** Agent-to-tool communication. Each agent connects to its tools via MCP servers. Write once, any agent can use the tool.
- **A2A (Agent-to-Agent Protocol):** Agent-to-agent communication. Agents discover each other via Agent Cards, delegate tasks via JSON-RPC. Framework-agnostic.

Why both? They solve different problems:

| Dimension | MCP | A2A |
|-----------|-----|-----|
| Connects | Agent ↔ Tool | Agent ↔ Agent |
| Primitive | Tool (function call) | Task (unit of work) |
| Discovery | Server config | Agent Card at /.well-known |
| Transport | stdio / SSE / Streamable HTTP | HTTP + JSON-RPC |
| Lifecycle | Request/response | submitted → working → completed |

### Capability Model

The unit of functionality is a **skill** (A2A) backed by **tools** (MCP):

```mermaid
graph LR
    A[Agent] -->|exposes| B[Skills]
    B -->|uses| C[Tools]
    C -->|provided by| D[MCP Servers]

linkStyle default stroke:#888,stroke-width:1.5px;
```

An agent declares skills (e.g., "analyze-data", "generate-report") in its Agent Card. Internally, each skill may invoke multiple MCP tools (database query, chart generation, file writing).

## Step 2: Data

### Agent Registry Schema

| Field | Type | Description |
|-------|------|-------------|
| agent_id | UUID | Unique identifier |
| name | string | Human-readable name |
| agent_card | JSONB | Full A2A Agent Card |
| team_id | FK | Owning team |
| version | string | Semantic version |
| status | enum | active, degraded, inactive |
| health_check_url | string | Liveness probe endpoint |
| last_health_check | timestamp | Last successful check |
| created_at | timestamp | Registration time |
| usage_stats | JSONB | Call count, success rate, avg latency |

### Tool Registry Schema

| Field | Type | Description |
|-------|------|-------------|
| tool_id | UUID | Unique identifier |
| server_name | string | MCP server name |
| connection_config | JSONB | Transport type, endpoint, auth |
| tools | JSONB[] | Array of tool schemas (from tools/list) |
| team_id | FK | Owning team |
| health_status | enum | healthy, unhealthy, unknown |
| access_policy | JSONB | Which agents can use this server |

### Task Store Schema

| Field | Type | Description |
|-------|------|-------------|
| task_id | UUID | A2A task ID |
| agent_id | FK | Agent handling the task |
| parent_task_id | FK | Parent task (for delegation chains) |
| state | enum | submitted, working, completed, failed, canceled |
| messages | JSONB[] | Conversation history |
| artifacts | JSONB[] | Produced outputs |
| trace_id | string | Distributed trace ID |
| cost_records | JSONB[] | Token/cost tracking |
| created_at | timestamp | Task creation |
| completed_at | timestamp | Task completion |

### Observability Data

| Data Type | Storage | Retention |
|-----------|---------|-----------|
| Traces | OpenTelemetry Collector → ClickHouse | 30 days |
| Metrics | Prometheus | 90 days |
| Logs | Loki | 14 days |
| Cost records | PostgreSQL | Permanent |

## Step 3: Core Components

### Agent Registry Service

**Responsibilities:** A2A Agent Card CRUD, skill-based search, health monitoring, access control.

**Agent Card Storage:**

```python
# Agent Card schema (A2A standard)
agent_card = {
    "name": "data-analysis-agent",
    "description": "Analyzes datasets and produces visualizations",
    "url": "https://agents.example.com/data-analysis/a2a",
    "version": "1.2.0",
    "capabilities": {
        "streaming": True,
        "pushNotifications": True,
        "stateTransitionHistory": True
    },
    "skills": [
        {
            "id": "analyze-dataset",
            "name": "Analyze Dataset",
            "description": "Perform statistical analysis on tabular data",
            "tags": ["data", "analytics", "statistics"],
            "examples": ["Analyze sales data for Q4 trends"]
        },
        {
            "id": "create-visualization",
            "name": "Create Visualization",
            "description": "Generate charts and graphs from data",
            "tags": ["visualization", "charts"],
            "examples": ["Create a bar chart of monthly revenue"]
        }
    ],
    "authentication": {
        "schemes": ["bearer"],
        "credentials": "OAuth2 token from platform auth service"
    }
}
```

**Skill-Based Search:**

The registry supports two search modes:

1. **Keyword search:** Match skill names, descriptions, and tags against the query.
2. **Semantic search:** Embed skill descriptions and query, find nearest neighbors via cosine similarity.

```python
async def search_agents(query: str, top_k: int = 5) -> list[AgentCard]:
    """Find agents whose skills match the query."""
    # Combine keyword + semantic scores
    keyword_results = await keyword_search(query, fields=["name", "description", "tags"])
    semantic_results = await vector_search(query, field="skill_embedding", top_k=top_k * 2)

    # Merge and rank by combined score
    merged = merge_results(keyword_results, semantic_results, weights=[0.4, 0.6])
    return merged[:top_k]
```

**Health Monitoring:**

```python
async def check_agent_health(agent: Agent) -> HealthStatus:
    """Periodic health check — fetch Agent Card and verify liveness."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{agent.url}/.well-known/agent.json")
            if resp.status_code == 200:
                return HealthStatus.HEALTHY
            return HealthStatus.DEGRADED
    except httpx.TimeoutException:
        return HealthStatus.UNHEALTHY
```

Run health checks every 60 seconds. After 3 consecutive failures, mark agent as inactive and remove from search results.

### Tool Registry Service

**Responsibilities:** MCP server catalog, automated tool discovery, permission management, health checks.

**Automated Discovery:**

When a new MCP server is registered, the registry connects and discovers available tools:

```python
async def discover_tools(server_config: ServerConfig) -> list[Tool]:
    """Connect to MCP server and discover available tools."""
    if server_config.transport == "stdio":
        transport = await stdio_client(server_config.command, server_config.args)
    elif server_config.transport == "streamable_http":
        transport = await streamable_http_client(server_config.url)

    async with ClientSession(transport[0], transport[1]) as session:
        await session.initialize()
        tools_response = await session.list_tools()
        return tools_response.tools
```

**Permission Management:**

Tool access is scoped by team and agent:

```python
tool_access_policy = {
    "tool_id": "uuid",
    "allowed_agents": ["agent-1", "agent-2"],
    "allowed_teams": ["data-team"],
    "rate_limit": {"requests_per_minute": 100},
    "max_concurrent": 10
}
```

### Gateway Service

**Responsibilities:** Protocol detection, authentication, rate limiting, request logging.

```mermaid
graph LR
    A[Incoming Request] --> B{Protocol Detection}
    B -->|/.well-known/agent.json| C[Agent Registry]
    B -->|JSON-RPC tasks/*| D[A2A Handler]
    B -->|JSON-RPC tools/*| E[MCP Handler]
    B -->|Unknown| F[404]
    D --> G[Auth Check]
    E --> G
    G --> H[Rate Limiter]
    H --> I[Route to Backend]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Protocol Detection:**

```python
async def detect_protocol(request: Request) -> Protocol:
    """Route based on URL path and JSON-RPC method."""
    if request.url.path == "/.well-known/agent.json":
        return Protocol.AGENT_CARD
    if request.url.path == "/a2a":
        body = await request.json()
        method = body.get("method", "")
        if method.startswith("tasks/"):
            return Protocol.A2A
    if request.url.path == "/mcp":
        return Protocol.MCP
    return Protocol.UNKNOWN
```

**Unified Authentication:**

Both MCP and A2A use OAuth 2.1 through the same identity provider:

```python
async def authenticate_request(request: Request) -> TokenInfo:
    """Validate OAuth token and return scopes."""
    token = request.headers.get("Authorization", "").replace("Bearer ", "")
    token_info = await validate_token(token)  # Verify with auth service

    # Scopes determine what the caller can do
    # agent:read — discover agents
    # agent:write — register/update agents
    # agent:invoke — send tasks to agents
    # tool:read — discover tools
    # tool:use — invoke MCP tools
    return token_info
```

### Orchestration Engine

**Responsibilities:** Task decomposition, agent selection, delegation routing, result aggregation.

```mermaid
graph TB
    A[Complex Task] --> B[LLM Planner]
    B --> C[Sub-task 1]
    B --> D[Sub-task 2]
    B --> E[Sub-task 3]
    C --> F[Agent Selection]
    D --> F
    E --> F
    F --> G[Agent Registry Search]
    G --> H[Delegate via A2A]
    H --> I[Collect Results]
    I --> J[Aggregate]
    J --> K[Final Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Task Decomposition:**

```python
async def decompose_task(task_description: str) -> list[SubTask]:
    """Use LLM to break complex task into sub-tasks."""
    planner_response = await llm.generate(
        system="You are a task planner. Break the task into independent sub-tasks.",
        user=f"Task: {task_description}\n\nReturn a JSON array of sub-tasks with: "
             f"description, required_skills, dependencies."
    )
    return parse_subtasks(planner_response)
```

**Agent Selection:**

```python
async def select_agent(sub_task: SubTask) -> AgentCard:
    """Find the best agent for a sub-task based on skills."""
    candidates = await agent_registry.search(
        query=sub_task.description,
        required_skills=sub_task.required_skills,
        top_k=5
    )

    # Rank by: skill match score, health status, historical success rate, latency
    ranked = rank_candidates(candidates, weights={
        "skill_score": 0.4,
        "success_rate": 0.3,
        "avg_latency": 0.2,
        "health": 0.1
    })
    return ranked[0]
```

**Delegation via A2A:**

```python
async def delegate_task(agent: AgentCard, sub_task: SubTask, context: dict) -> TaskResult:
    """Send sub-task to agent via A2A protocol."""
    a2a_client = A2AClient(agent.url)

    # Check capabilities
    if agent.capabilities.get("streaming"):
        # Use streaming for real-time progress
        async for event in a2a_client.send_subscribe(
            message=format_task_message(sub_task, context),
            metadata={"parent_task_id": context["task_id"]}
        ):
            if event.type == "TaskStatusUpdateEvent":
                await update_progress(context["task_id"], event.status)
            elif event.type == "TaskArtifactUpdateEvent":
                await store_artifact(context["task_id"], event.artifact)
        return await a2a_client.get_task(event.task_id)
    else:
        # Synchronous delegation
        return await a2a_client.send_task(
            message=format_task_message(sub_task, context)
        )
```

**Fallback Handling:**

```python
async def delegate_with_fallback(sub_task: SubTask, context: dict) -> TaskResult:
    """Try primary agent, then alternatives, then escalate to human."""
    candidates = await select_agents(sub_task, top_k=3)

    for agent in candidates:
        try:
            result = await delegate_task(agent, sub_task, context)
            if result.state == "completed":
                return result
        except AgentUnavailableError:
            continue  # Try next candidate

    # All agents failed — escalate to human
    return await escalate_to_human(sub_task, context)
```

### Observability Stack

**Distributed Tracing:**

Every request gets a trace ID that propagates across A2A task delegations and MCP tool calls:

```python
# Trace propagation in A2A delegation
async def delegate_with_tracing(agent, task, parent_context):
    trace_id = parent_context.trace_id
    span = tracer.start_span(
        name=f"a2a.delegate.{agent.name}",
        attributes={
            "agent.name": agent.name,
            "task.id": task.id,
            "trace.id": trace_id
        }
    )

    # Pass trace context in A2A message metadata
    task.message.metadata["trace_id"] = trace_id
    task.message.metadata["parent_span_id"] = span.span_id

    result = await delegate_task(agent, task, parent_context)
    span.end()
    return result
```

**Cost Tracking:**

```python
@dataclass
class CostRecord:
    task_id: str
    agent_id: str
    tool_id: str | None  # None for agent-level costs
    tokens_in: int
    tokens_out: int
    model: str
    cost_usd: float
    timestamp: datetime
```

Costs are tracked at two levels:
- **Agent-level:** LLM inference tokens consumed by the agent's reasoning
- **Tool-level:** API calls made through MCP tools (e.g., database queries, search calls)

**Dashboards:**

| Dashboard | Key Metrics |
|-----------|------------|
| Agent Utilization | Tasks/minute, success rate, p50/p95 latency per agent |
| Tool Health | Call success rate, latency distribution, error types per tool |
| Cost Overview | Cost per task, per agent, per team; cost trends over time |
| Delegation Chains | Task → sub-task graphs, bottleneck identification |
| Error Analysis | Failure rates by type, retry counts, escalation rates |

## Step 4: Serving & Inference

### Latency Budgets

| Operation | Target | Strategy |
|-----------|--------|----------|
| Agent discovery | < 100ms | Redis cache for Agent Cards (TTL 5min) |
| Tool discovery | < 100ms | Cache tool schemas after first connection |
| MCP tool call | < 2s | Connection pooling, keep-alive |
| Simple A2A task | < 30s | Direct agent invocation |
| Complex delegated task | < 5min | Streaming progress, async execution |
| Full orchestration | < 10min | Parallel sub-task execution |

### Caching Strategy

```python
# Agent Card cache
cache = RedisCache(ttl=300)  # 5 minutes

async def get_agent_card(agent_id: str) -> AgentCard:
    cached = await cache.get(f"agent_card:{agent_id}")
    if cached:
        return cached

    card = await agent_registry.get(agent_id)
    await cache.set(f"agent_card:{agent_id}", card, ttl=300)
    return card
```

### Session Management

- **Active tasks:** Redis for real-time state (task progress, SSE connections)
- **Completed tasks:** PostgreSQL for history and audit trail
- **Artifacts:** S3 for large outputs (files, images), inline for small text

### Concurrency

- 10K+ concurrent tasks, each potentially involving multiple agent interactions
- Connection pooling: maintain warm connections to frequently-used MCP servers
- Agent-side rate limiting: respect each agent's declared limits from Agent Card

## Step 5: Evaluation & Iteration

### Platform Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| Task success rate | % of tasks completed successfully | > 95% |
| Agent utilization | % of registered agents actively handling tasks | > 30% |
| Cost per task | Average USD per completed task | < $0.50 |
| P99 latency | 99th percentile task completion time | < 60s |
| Discovery latency | Time to find a suitable agent | < 100ms |

### Agent Quality Tracking

```python
async def evaluate_agent(agent_id: str, window_days: int = 7) -> AgentQuality:
    """Compute rolling quality metrics for an agent."""
    tasks = await get_completed_tasks(agent_id, window_days)
    return AgentQuality(
        success_rate=sum(1 for t in tasks if t.state == "completed") / len(tasks),
        avg_latency=mean(t.duration for t in tasks),
        user_satisfaction=mean(t.feedback_score for t in tasks if t.feedback_score),
        skill_coverage=len(set(t.skill_used for t in tasks))
    )
```

### A/B Testing

New agent versions are deployed as canary:

1. Register new version with `canary_weight: 0.1` (10% of traffic)
2. Monitor success rate and latency for 24 hours
3. If metrics are better or equal, increase to 50%, then 100%
4. If metrics degrade, auto-rollback to previous version

## Step 6: Edge Cases & Scale

### Agent Unavailability

```python
class CircuitBreaker:
    """Stop calling an agent that's failing repeatedly."""
    def __init__(self, failure_threshold=3, recovery_timeout=60):
        self.failure_count = 0
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.last_failure_time = None
        self.state = "closed"  # closed = healthy, open = blocked

    async def call(self, agent, task):
        if self.state == "open":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "half-open"
            else:
                raise CircuitOpenError(f"Agent {agent.name} is circuit-broken")

        try:
            result = await agent.execute(task)
            if self.state == "half-open":
                self.state = "closed"
                self.failure_count = 0
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
            raise
```

### Circular Delegation Detection

Agent A delegates to Agent B, which delegates back to Agent A — infinite loop.

```python
async def check_delegation_cycle(task_id: str, new_agent_id: str) -> bool:
    """Detect if delegating to new_agent would create a cycle."""
    chain = await get_delegation_chain(task_id)
    agent_ids_in_chain = [step.agent_id for step in chain]
    return new_agent_id in agent_ids_in_chain

MAX_DELEGATION_DEPTH = 5

async def enforce_delegation_depth(task_id: str) -> bool:
    """Reject delegations beyond the max depth."""
    chain = await get_delegation_chain(task_id)
    return len(chain) < MAX_DELEGATION_DEPTH
```

### Cost Explosion Protection

```python
cost_budgets = {
    "task": {"max_usd": 5.0, "max_tokens": 500_000},
    "agent": {"max_usd_per_hour": 50.0},
    "team": {"max_usd_per_day": 500.0}
}

async def check_budget(task_id: str, agent_id: str, team_id: str) -> bool:
    """Reject requests that would exceed budget caps."""
    task_cost = await get_task_cost(task_id)
    if task_cost >= cost_budgets["task"]["max_usd"]:
        raise BudgetExceededError(f"Task {task_id} exceeded ${cost_budgets['task']['max_usd']} budget")
    return True
```

### Data Leakage Across Trust Boundaries

```python
async def sanitize_cross_org_message(message: Message, source_org: str, dest_org: str) -> Message:
    """Redact PII and sensitive data when crossing org boundaries."""
    if source_org != dest_org:
        # Strip internal metadata
        message.metadata.pop("internal_notes", None)
        message.metadata.pop("trace_id", None)  # Don't leak internal traces

        # Redact PII from text parts
        for part in message.parts:
            if part.type == "text":
                part.text = await pii_redactor.redact(part.text)
    return message
```

### Schema Evolution

When an Agent Card or tool schema changes:

1. **Version the schemas:** Include version in Agent Card and tool names
2. **Backward compatibility:** New fields must be optional; removing fields requires deprecation period
3. **Validation at gateway:** Reject requests using deprecated schemas after grace period
4. **Notification:** Alert registered consumers when schemas change

## Common Mistakes

!!! warning "What Candidates Miss"
    - **Over-centralizing:** Making the orchestrator a bottleneck instead of enabling peer-to-peer A2A communication between agents
    - **No cost governance:** Agents calling agents calling tools without budget tracking — costs spiral quickly
    - **Tight coupling to specific LLM providers:** The platform should be model-agnostic; agents choose their own models
    - **Ignoring cold start:** First-time agent discovery and MCP server connection setup can add seconds of latency — pre-warm connections
    - **No circuit breakers:** A failing agent cascades failures to every agent that delegates to it
    - **Missing distributed tracing:** Can't debug failures that span A2A hops and MCP tool calls without trace propagation

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Clarify requirements | Scale (100s of agents), cross-team (internal first), trust model, latency |
| 3-8 min | High-level architecture | Draw the diagram: Gateway → Registries → Orchestration → Execution. Explain protocol choices (MCP for tools, A2A for agents) |
| 8-15 min | Registry deep dive | Agent Registry (Agent Card CRUD, skill search, health monitoring) + Tool Registry (MCP server catalog, automated discovery, permissions) |
| 15-22 min | Orchestration engine | Task decomposition via LLM planner, agent selection by skill matching, A2A delegation with streaming, fallback handling, cost budgets |
| 22-27 min | Cross-cutting concerns | OAuth 2.1 for both protocols, distributed tracing across A2A+MCP, cost attribution per agent/tool/team |
| 27-30 min | Edge cases & scaling | Circuit breakers, circular delegation detection, cost explosion protection, schema evolution |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why use both MCP and A2A in an agent platform instead of just one protocol?", "options": ["MCP handles authentication while A2A handles data transfer", "MCP connects agents to tools; A2A connects agents to agents — they solve different problems", "A2A is newer and replaces MCP", "MCP is for Python agents; A2A is for JavaScript agents"], "correct": 1, "explanation": "MCP is a protocol for agent-to-tool communication (discovering and invoking tools like databases, APIs, etc.). A2A is a protocol for agent-to-agent communication (discovery, task delegation, status tracking). They operate at different layers of the agent stack and are complementary, not competing."}, {"question": "What is the primary risk of an orchestration engine that decomposes tasks and delegates to multiple agents?", "options": ["The LLM planner may generate sub-optimal decompositions", "Agent selection may pick the wrong agent", "Costs can spiral without budget controls, and failures cascade across delegation chains", "All of the above"], "correct": 3, "explanation": "All three are real risks. LLM planners can produce poor decompositions, agent selection can mismatch skills, and without proper budget caps and circuit breakers, costs explode and failures cascade. A robust platform needs guardrails for all three."}, {"question": "How should the platform handle an agent that repeatedly fails health checks?", "options": ["Remove it from the registry permanently", "Mark it as inactive, remove from search results, use circuit breaker pattern", "Ignore failures since agents are stateless", "Restart the agent automatically"], "correct": 1, "explanation": "The circuit breaker pattern stops routing requests to a failing agent after a threshold of failures, then periodically probes to check recovery. The agent is marked inactive and removed from search results but stays in the registry for potential reactivation. Permanent removal loses configuration; ignoring failures cascades errors."}, {"question": "When an A2A agent delegates a task to another agent that uses MCP tools, how should authentication work?", "options": ["Each agent manages its own credentials independently", "The platform provides a unified OAuth provider with scoped tokens that propagate through delegation chains", "Skip authentication for internal agents", "Use API keys embedded in the Agent Card"], "correct": 1, "explanation": "A unified OAuth provider issues scoped tokens that propagate through the delegation chain. Each hop gets a token with only the permissions it needs (least privilege). This avoids credential sprawl and enables audit trails across the full delegation chain."}, {"question": "What mechanism prevents circular delegation (Agent A → Agent B → Agent A)?", "options": ["Agents refuse all delegation requests", "The platform tracks delegation chains per task and rejects delegations that would create cycles", "Use timeouts to break infinite loops", "Agents can only delegate once per task"], "correct": 1, "explanation": "The platform maintains a delegation chain per task (task_id → list of agent hops). Before delegating, it checks if the target agent is already in the chain. This prevents cycles at the platform level without requiring agents to implement their own detection. A max depth limit (e.g., 5) provides an additional safety net."}]'></div>
