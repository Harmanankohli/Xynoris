---
title: Agent Safety & Guardrail Patterns
tags:
  - genai
  - agentic-systems
  - agent-safety
  - guardrails
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Agent Safety & Guardrail Patterns

## TL;DR

Agent safety is harder than LLM safety because agents *act* in the world — they call APIs, write files, send emails, execute code. A prompt injection that leaks a chat history is bad; one that makes your agent delete a production database is catastrophic. Guardrails must constrain not just what the model *says* but what the agent *does*: token and cost budgets, tool-level permissions, action journaling, sandboxed execution, and human escalation for dangerous operations. Layered defense — multiple independent guardrails that catch different failure modes — beats any single safety measure.

**Interview key**: Show you understand that agent safety is about constraining actions, not just outputs. Name the layers and how they interact.

???+ eli5 "🧸 Explain Like I'm 5"
    A chatbot that says something wrong can be corrected; an agent that deletes your files cannot. Agent guardrails are like the locks, cameras, and vault doors in a bank — not one big lock, but many layers that each catch different kinds of problems. One layer limits what tools the agent can use, another logs every action, another asks a human before anything irreversible happens. If one layer fails, the others still protect you.

---

## Intuition — The Bank Vault Analogy

A bank doesn't have one lock on the vault. It has a lock, an alarm, cameras, guards, vault doors, dual-control keys, and a time lock. Each layer addresses a different failure mode:
- The lock stops casual thieves (simple guardrails)
- The alarm detects break-in attempts (monitoring)
- The time lock prevents after-hours access (temporal constraints)
- Dual control requires two people for high-value access (human escalation)

Agent guardrails work the same way. No single guardrail is sufficient. You layer them — budget limits, permissions, sandboxing, journaling, human escalation — because each protects against a different failure mode and the layers overlap for defense in depth.

---

## How It Works

### 1. Budget and Resource Controls

The most basic guardrail: limit what the agent can consume. Without budgets, an agent can run up a $10,000 bill in an hour.

**What to track:**
- **Token budget**: Total tokens consumed (input + output) per session
- **Cost budget**: Dollar limit per task, session, or day
- **Time budget**: Maximum wall-clock time for execution
- **Iteration limit**: Maximum LLM calls or tool calls per task

```python
from dataclasses import dataclass
from datetime import datetime, timedelta
import time

class BudgetExceeded(Exception):
    pass

@dataclass
class BudgetTracker:
    token_limit: int = 100_000
    cost_limit: float = 1.0   # dollars
    time_limit_seconds: int = 300
    iteration_limit: int = 50

    tokens_used: int = 0
    cost_incurred: float = 0.0
    start_time: float = 0.0
    iterations: int = 0

    def check(self):
        if self.tokens_used > self.token_limit:
            raise BudgetExceeded(f"Token budget exceeded: {self.tokens_used} > {self.token_limit}")
        if self.cost_incurred > self.cost_limit:
            raise BudgetExceeded(f"Cost budget exceeded: ${self.cost_incurred:.2f} > ${self.cost_limit:.2f}")
        if time.time() - self.start_time > self.time_limit_seconds:
            raise BudgetExceeded(f"Time budget exceeded")
        if self.iterations > self.iteration_limit:
            raise BudgetExceeded(f"Iteration limit exceeded: {self.iterations} > {self.iteration_limit}")

    def record_llm_call(self, input_tokens: int, output_tokens: int, cost: float):
        self.tokens_used += input_tokens + output_tokens
        self.cost_incurred += cost
        self.iterations += 1
        self.check()

    def record_tool_call(self):
        self.iterations += 1
        self.check()

class BudgetAwareAgent:
    def __init__(self, llm_client, tools: list, budget: BudgetTracker):
        self.llm = llm_client
        self.tools = tools
        self.budget = budget

    def run(self, task: str) -> str:
        self.budget.start_time = time.time()
        messages = [{"role": "user", "content": task}]

        while True:
            response = self.llm.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                tools=self.tools,
            )
            msg = response.choices[0].message

            # Track LLM usage
            usage = response.usage
            self.budget.record_llm_call(
                usage.prompt_tokens,
                usage.completion_tokens,
                cost_per_token(usage)
            )

            if not msg.tool_calls:
                return msg.content

            messages.append(msg)
            for tc in msg.tool_calls:
                self.budget.record_tool_call()
                # Execute tool (with permission check — see next section)
                result = execute_with_permissions(tc)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
```

**Why budgets are important**: They are the last line of defense against runaway agents. Even if every other guardrail fails, the budget caps the damage.

### 2. Permission Systems

Principle of least privilege: the agent should have the minimum permissions needed for its task. Permission systems operate at multiple levels.

**Tool-level permissions:** Which tools can the agent call?

```python
TOOL_REGISTRY = {
    "read_file": ToolPermission(read=True, write=False, scope="/data/uploads/"),
    "write_file": ToolPermission(read=False, write=True, scope="/data/outputs/"),
    "send_email": ToolPermission(
        read=False, write=False,
        require_approval=True,  # Always requires human
        scope=["@company.com"],  # Only internal recipients
    ),
    "execute_sql": ToolPermission(
        read=True, write=True,
        scope=["analytics_db"],
        require_approval=True,  # Requires human for writes
    ),
    "search_web": ToolPermission(read=True, write=False, scope=None),
}
```

**Action-level permissions:** Within a tool, what actions can the agent perform?

```python
class ActionPermission(BaseModel):
    can_read: bool = False
    can_write: bool = False
    can_delete: bool = False
    can_execute: bool = False

# A file system tool might have different permissions per directory
FILE_PERMISSIONS = {
    "/data/inputs/": ActionPermission(can_read=True),
    "/data/outputs/": ActionPermission(can_read=True, can_write=True),
    "/data/configs/": ActionPermission(can_read=True),
    "/etc/": ActionPermission(),  # No permissions at all
    "/": ActionPermission(),      # Root is locked
}
```

**Dynamic permission escalation:** When the agent needs to perform an action beyond its current permissions, it must request escalation — which triggers a human approval gate.

```python
def execute_with_permissions(tool_call) -> str:
    tool_name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)

    perm = TOOL_REGISTRY.get(tool_name)
    if not perm:
        return json.dumps({"error": f"Tool '{tool_name}' is not in the registry"})

    if perm.require_approval:
        # Submit to human review queue
        request_id = submit_for_approval(tool_name, args)
        return json.dumps({"status": "pending_approval", "request_id": request_id})

    # Read-only tools can auto-execute
    if perm.read and not perm.write:
        return execute_tool(tool_name, args)

    # Write operations with scope check
    if perm.write:
        if not is_within_scope(tool_name, args, perm.scope):
            return json.dumps({"error": "Action outside permitted scope"})
        return execute_tool(tool_name, args)

    return json.dumps({"error": "No permissions for this action"})
```

### 3. Sandboxing and Isolation

The agent's execution environment must be isolated from critical systems.

**Code execution sandboxing:** If the agent can write and execute code, run it in an isolated container. Docker is the minimum. For higher security, use gVisor or Firecracker micro-VMs.

```python
import subprocess
import tempfile
import os

def run_code_in_sandbox(code: str, language: str = "python") -> str:
    """Execute untrusted code in a sandboxed container."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=f".{language}", delete=False) as f:
        f.write(code)
        fpath = f.name

    try:
        result = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--memory", "256m",
             "--cpus", "1", "--read-only", "--timeout", "30",
             "-v", f"{fpath}:/code.{language}", "sandbox-python",
             "python", f"/code.{language}"],
            capture_output=True, text=True, timeout=30
        )
        return result.stdout if result.returncode == 0 else result.stderr
    finally:
        os.unlink(fpath)
```

**Network isolation:** Whitelist allowed endpoints. Block all others.

```python
ALLOWED_ENDPOINTS = {
    "api.openweathermap.org",
    "api.github.com",
    "api.stripe.com",
    "slack.com/api",
}
DENY_LIST = {"localhost", "127.0.0.1", "169.254.169.254"}  # No SSRF

def validate_endpoint(url: str) -> bool:
    from urllib.parse import urlparse
    parsed = urlparse(url)
    hostname = parsed.hostname
    if hostname in DENY_LIST:
        return False
    if not any(hostname.endswith(allowed) for allowed in ALLOWED_ENDPOINTS):
        return False
    return True
```

**State isolation:** No cross-session contamination. Each agent session gets its own context, its own temporary storage, and its own namespace. Session A cannot access Session B's data.

### 4. Rollback and Recovery

When things go wrong, you need to undo the agent's actions.

**Action journaling:** Every tool call is logged with before/after state. This gives you an audit trail and the data needed for rollback.

```python
from datetime import datetime
import json

class ActionJournal:
    def __init__(self):
        self.entries: list[dict] = []

    def log(self, action: str, parameters: dict, result: str, before_state: dict = None):
        self.entries.append({
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "parameters": parameters,
            "result": result,
            "before_state": before_state,
        })

    def undo_last(self) -> bool:
        if not self.entries:
            return False
        last = self.entries.pop()
        if last["before_state"]:
            restore_state(last["before_state"])
        return True
```

**Checkpointing:** Save the agent's state at regular intervals. If something goes wrong, restore from the last checkpoint.

**Dead man's switch:** If the agent stops sending heartbeats (crash, timeout, runaway), trigger a recovery procedure — kill all sub-processes, revoke temporary credentials, alert the human operator.

### 5. Output Safety

Everything the agent produces should be filtered before reaching the user or external systems.

```python
def safe_output(content: str) -> str:
    # PII redaction
    content = redact_emails(content)
    content = redact_api_keys(content)
    # Prompt injection check — does the output contain instructions to bypass guardrails?
    if detect_injection(content):
        content = "[Output blocked by safety filter]"
    # Excessive agency check — is the agent trying to do something it shouldn't?
    if detect_excessive_agency(content):
        content = "[Action blocked by safety filter]"
    return content
```

**What to filter:**
- **PII**: Emails, phone numbers, addresses, API keys, passwords
- **Prompt injection**: Output that contains instructions to modify system behavior
- **Excessive agency**: Output that assumes permissions the agent doesn't have ("I've deleted your account")
- **Harmful content**: Toxicity, bias, unsafe code patterns

---

## Architecture: Layered Guardrails

```mermaid
flowchart TD
    subgraph "Agent Loop"
        I[Input] --> P[Permission Check]
        P --> B[Budget Check]
        B --> A[Execute Action]
        A --> OF[Output Filter]
        OF --> J[Action Journal]
        J --> R{Return Result}
    end

    subgraph "Guardrail Layers"
        L1[Layer 1: Permissions]
        L2[Layer 2: Budget]
        L3[Layer 3: Sandboxing]
        L4[Layer 4: Output Safety]
        L5[Layer 5: Journaling]
        L6[Layer 6: Human Escalation]
    end

    L1 --> P
    L2 --> B
    L3 --> A
    L4 --> OF
    L5 --> J
    L6 -.->|On escalation| A

linkStyle default stroke:#888,stroke-width:1.5px;
```

Each layer operates independently. If one fails, the others catch the problem.

---

## Interview Angle

**Q: How are agent guardrails different from LLM guardrails?**

A: LLM guardrails constrain what the model *says* — content filters, topic restrictions, bias mitigation. Agent guardrails must also constrain what the agent *does* — tool calls, API requests, file operations, code execution. An agent can cause real-world damage (deleting files, sending emails, authorizing payments) that an LLM alone cannot.

**Q: Walk me through your budget control system.**

A: Track four metrics per session: token count, dollar cost, wall-clock time, and iteration count. Wrap every LLM call and tool call with a tracker that checks all four limits. If any limit is exceeded, raise BudgetExceeded — which triggers graceful shutdown: save state, revoke credentials, alert the operator.

**Q: How do you implement least-privilege permissions for an agent?**

A: Level 1: Tool-level — which tools the agent can call. Level 2: Action-level — within a tool, what operations (read, write, delete, execute). Level 3: Scope-level — which specific resources (directories, tables, endpoints). Escalation requires human approval. Configure permissions per agent role, not per agent instance.

**Q: What's your approach to code execution safety?**

A: Never execute generated code on the host. Always use a sandbox — Docker container with no network access, memory limits, read-only filesystem, and a strict timeout. For higher-security environments, use gVisor or Firecracker micro-VMs. Log every execution attempt regardless of success or failure.

**Q: How do you handle rollback when an agent takes a bad action?**

A: Action journaling with before/after state snapshots. Every write operation records the state before modification. If rollback is needed, replay the snapshots in reverse order. For destructive operations (deletes), require human approval before execution — prevention is cheaper than recovery.

**Q: What's the dead man's switch pattern?**

A: The agent sends a periodic heartbeat to a monitor service. If the heartbeat stops (agent crashes, enters infinite loop, network partition), the monitor triggers recovery: terminate the agent process, revoke temporary credentials, log the event, alert the on-call engineer. This catches failures the agent itself can't report.

**Q: How do you prevent prompt injection in agent outputs?**

A: Two layers. First, input filtering — detect injection attempts before they reach the agent. Second, output filtering — scan the agent's output for instructions that modify system behavior, requests for credential escalation, or commands that should not be in the output. The output filter is the last defense — never skip it.

---

## Common Follow-Up Questions

1. **How do you test guardrails?**

   Red-team the agent. Write test cases for every guardrail: exceed budget, call unknown tool, request unauthorized action, inject prompt, attempt SSRF. Automate these as integration tests.

2. **What's the most common guardrail failure?**

   Misconfigured permissions. An agent gets read-write when it should only have read. Audit permissions regularly.

3. **How do guardrails affect latency?**

   Each check adds milliseconds. Budget checks are fast (<1ms). Sandboxing adds seconds. For low-latency applications, cache permission decisions and use lighter sandboxing.

4. **Can guardrails be bypassed?**

   Yes, if they're implemented in-process with the agent. A compromised agent can disable its own guardrails. Guardrails should run in a separate process or service that the agent cannot modify.

5. **What's the cost of guardrails?**

   Development cost is significant (permission systems, sandboxing, journaling). Runtime cost is moderate — sandboxing adds compute overhead, journaling adds storage. Skip guardrails at your own risk.

---

## Common Mistakes

- **Single-layer guardrails**: One guardrail will fail. Layer them — permissions, budgets, sandboxing, filtering, journaling. Defense in depth.
- **In-process guardrails**: The agent should not control its own guardrails. Run them in a separate monitoring process.
- **No budget for debugging**: When a guardrail trips, you need to know why. Log every guardrail check with enough context to debug.
- **Ignoring state isolation**: Session A's leaked data shouldn't contaminate Session B. Isolate state at the session level.
- **Not testing guardrail bypass**: Assume attackers will try to bypass every guardrail. Red-team your own system.

---

## Connections

- **Tool Use**: Guardrails wrap every tool call with permission checks and validation. See [Tool Use](tool-use.md).
- **Agent Architectures**: Deep Agents need the most guardrails — they run longest and have the most opportunity for damage. See [Agent Architectures](agent-architectures.md).
- **Prompt Injection**: Input and output filtering are critical guardrails against prompt injection attacks. See [Prompt Injection Deep Dive](../security/prompt-injection-deep-dive.md).
- **Excessive Agency**: Guardrails prevent agents from taking actions beyond their authority. See [Output Handling & Excessive Agency](../security/output-handling-excessive-agency.md).
- **Human-in-the-Loop**: Permission escalation and approval gates depend on HITL patterns. See [Human-in-the-Loop](human-in-the-loop.md).
- **Personal AI Assistant Case Study**: Trust tiering and Docker sandboxing in a real self-hosted multi-channel system. See [Personal AI Assistant](../../ml-system-design/genai-case-studies/personal-ai-assistant.md).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes agent safety guardrails different from standard LLM safety guardrails?", "options": ["Agent guardrails are easier to implement than LLM guardrails", "Agent guardrails must constrain actions (tool calls, API requests, file ops) in addition to outputs", "There is no difference — same guardrails work for both", "Agent guardrails only apply to code execution"], "correct": 1, "explanation": "LLM guardrails constrain what the model says — content filters, topic restrictions. Agent guardrails must also constrain what the agent does — tool calls, API requests, file operations, code execution. An agent can cause real-world damage that an LLM alone cannot."}, {"question": "What is the purpose of budget controls in an agent system?", "options": ["To make the agent run faster by limiting resources", "To serve as the last line of defense against runaway agents — capping damage regardless of other failures", "To prevent the agent from using too many tools", "To reduce latency by limiting LLM calls"], "correct": 1, "explanation": "Budget controls (token, cost, time, iteration limits) are the last line of defense. Even if every other guardrail fails, the budget caps the damage. They are simple, reliable, and hard to bypass."}, {"question": "What is the principle of least privilege in the context of agent permissions?", "options": ["Give the agent the minimum permissions needed for its task, at tool, action, and scope levels", "Give the agent full permissions and restrict only when problems arise", "Use a single permission level for all agents to simplify management", "Restrict the agent to read-only permissions for all tools"], "correct": 0, "explanation": "Least privilege means the agent gets exactly the permissions it needs — no more. Configure tool-level (which tools), action-level (read/write/delete/execute within a tool), and scope-level (specific directories, tables, endpoints). Escalation requires human approval."}, {"question": "Why should guardrails run in a separate process from the agent?", "options": ["Running in a separate process is always faster", "A compromised agent running in the same process could disable its own guardrails", "Guardrails need special hardware access that the agent shouldn&#39;t have", "Separate processes consume fewer resources"], "correct": 1, "explanation": "If guardrails run in-process with the agent, a compromised agent can disable them. Guardrails should run in a separate monitoring process or service that the agent cannot modify. This is the security principle of separation of duties — the guard and the guarded are independent."}, {"question": "What is the dead man&#39;s switch pattern?", "options": ["A switch that kills the agent if it violates guardrails", "The agent sends periodic heartbeats; if heartbeats stop, a monitor triggers recovery — terminate, revoke credentials, alert operators", "A safety measure that requires two humans to approve agent actions", "A timeout that automatically shuts down the agent after a fixed period"], "correct": 1, "explanation": "The agent sends periodic heartbeats to a monitor. If the heartbeat stops (crash, infinite loop, network partition), the monitor triggers recovery: terminate the agent, revoke temporary credentials, log the event, alert the on-call engineer. This catches failures the agent itself cannot report."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="agent-safety-guardrails" data-cards='[{"front": "How are agent guardrails different from LLM guardrails?", "back": "LLM guardrails constrain what the model says — content filters and topic restrictions. Agent guardrails must also constrain what the agent does — tool calls, API requests, file operations, and code execution that can cause real-world damage."}, {"front": "What are the five budget controls every agent should have?", "back": "Token budget (total tokens consumed), cost budget (dollar limit per task), time budget (maximum wall-clock time), iteration limit (maximum LLM or tool calls), and tool call limit per session."}, {"front": "What is the principle of least privilege for agents?", "back": "The agent receives exactly the minimum permissions needed at three levels: tool-level (which tools), action-level (read, write, delete, execute within a tool), and scope-level (specific directories, tables, endpoints)."}, {"front": "What is action journaling?", "back": "Logging every tool call with before and after state snapshots, timestamps, and parameters. Provides an audit trail for debugging and enables rollback by replaying snapshots in reverse order."}, {"front": "What is the dead man's switch pattern?", "back": "The agent sends periodic heartbeats to a monitor service. If heartbeats stop due to crash, infinite loop, or network partition, the monitor terminates the agent, revokes credentials, logs the event, and alerts the operator."}, {"front": "How do you implement code execution safety?", "back": "Never execute generated code on the host. Use Docker containers with no network, memory limits, a read-only filesystem, and a strict timeout. For higher security, use gVisor or Firecracker micro-VMs."}, {"front": "Why should guardrails run in a separate process?", "back": "If guardrails are implemented in-process with the agent, a compromised agent can disable its own guardrails. Guardrails must run in a separate process or service that the agent cannot modify."}, {"front": "What is layered defense for agent guardrails?", "back": "Multiple independent guardrails — permissions, budgets, sandboxing, output filtering, and action journaling — so if one layer fails, the others catch the problem. No single guardrail is sufficient."}, {"front": "How do you test guardrail effectiveness?", "back": "Red-team the agent with test cases for every guardrail: exceed budget, call an unknown tool, request unauthorized actions, inject prompt injection, and attempt SSRF. Automate these as integration tests."}, {"front": "What is the most common guardrail failure in production?", "back": "Misconfigured permissions where an agent gets read-write access when it should only have read. Permissions drift over time as agents and tools evolve. Regular permission audits are essential."}]'></div>
