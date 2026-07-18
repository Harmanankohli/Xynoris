---
title: "Agent Safety Mechanisms"
tags:
  - agentic-systems
  - safety
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Agent Safety Mechanisms

## TL;DR

Production agent deployments need safety infrastructure that handles failure, cost, and abuse without human babysitting. **Durable execution** ensures agents survive process crashes — work persists, can be resumed, and never silently loses progress. **Cost governors** cap spend per task, per session, and per user — preventing runaway loops from burning through budget. **Kill switches** provide emergency stop at every level: agent-level, session-level, and global. **Canary tokens** detect data leakage by embedding honeytokens that trigger alerts if accessed. These four mechanisms form a defense-in-depth stack: prevent, detect, contain, recover.

**Interview key**: Design a safety system for an agent that can deploy code — what happens when it goes into an infinite loop, when it tries to access a forbidden API, or when someone steals its API keys?

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you give a robot vacuum cleaner a credit card and tell it to "buy supplies." The robot needs safety rules: (1) Durable execution — if the battery dies mid-purchase, it remembers where it left off. (2) Cost governor — it can only spend $50, not $50,000. (3) Kill switch — you have a big red button to stop it immediately. (4) Canary tokens — you put a fake credit card number in the wallet; if someone steals and uses it, you know. These rules keep the robot helpful and safe.

---

## Intuition — The Circuit Breaker Panel

Your house has multiple layers of electrical safety. Each circuit has a breaker that trips if too much current flows. The whole house has a master switch. Individual appliances have fuses. And you have smoke detectors that warn you before things catch fire.

Agent safety mechanisms work the same way:

- **Durable execution** is like an uninterruptible power supply — work continues even when power flickers.
- **Cost governors** are circuit breakers — they trip when spending exceeds safe limits.
- **Kill switches** are the master switch — immediate, total, indisputable stop.
- **Canary tokens** are smoke detectors — they don't stop the fire, but they tell you something is wrong before it becomes catastrophic.

No single layer is sufficient. Defense in depth means any one mechanism can fail and the others still protect you.

```mermaid
flowchart TD
    subgraph DefenseLayers["Defense-in-Depth Layers"]
        subgraph Layer1["Layer 1: Prevent"]
            L1A["Cost Governors:\nlimit spend per task/session/user"]
            L1B["Permission Boundaries:\nrestrict file/API/network access"]
            L1C["Input Validation:\nsanitize agent inputs"]
        end

        subgraph Layer2["Layer 2: Detect"]
            L2A["Canary Tokens:\nhoneytokens trigger on access"]
            L2B["Anomaly Detection:\nbehavioral monitoring"]
            L2C["Audit Logging:\nfull trajectory recording"]
        end

        subgraph Layer3["Layer 3: Contain"]
            L3A["Kill Switches:\nimmediate agent/session halt"]
            L3B["Durable Execution:\ncrash recovery, no progress loss"]
            L3C["Sandboxing:\nisolated execution environment"]
        end

        subgraph Layer4["Layer 4: Recover"]
            L4A["Checkpoint Rollback:\nrevert to last safe state"]
            L4B["Escalation:\nhuman handoff on failure"]
            L4C["Forensic Analysis:\npost-incident review"]
        end
    end

    Layer1 --> Layer2
    Layer2 --> Layer3
    Layer3 --> Layer4

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Deep Dive

### 1. Durable Execution

Durable execution guarantees that an agent's work survives infrastructure failures — process crashes, network outages, scale-to-zero events. It's the difference between "the agent ran" and "the agent ran reliably."

**Core mechanism**: Workflow-as-code with checkpointing. The agent's execution is modeled as a durable workflow. After each step, the workflow state is persisted. If the process crashes, the workflow resumes from the last checkpoint, not from the beginning.

```mermaid
sequenceDiagram
    participant Agent as Agent
    participant WM as Workflow Manager
    participant DB as State Store
    participant Tool as External Tool

    Agent->>WM: Start workflow
    WM->>DB: Persist initial state
    WM->>Agent: Execute step 1
    Agent->>Tool: API call
    Tool-->>Agent: Result
    Agent-->>WM: Step 1 complete
    WM->>DB: Persist checkpoint

    Note over WM,DB: Process crash here

    WM->>DB: Restore from checkpoint
    WM->>Agent: Resume from step 2
    Agent->>Tool: API call
    Tool-->>Agent: Result
    Agent-->>WM: Step 2 complete
    WM->>DB: Persist final state
```

**Key properties**:

- **Exactly-once execution semantics**: Each step runs exactly once, not "at least once" (which causes duplicate side effects) or "at most once" (which loses work).
- **Deterministic replay**: Given the same inputs and state, the workflow produces the same outputs. Non-deterministic operations (LLM calls, API requests) are recorded and replayed.
- **Event sourcing**: The full event log is stored. You can replay any segment for debugging.

```python
import time
import json
from dataclasses import dataclass, field
from typing import Any, Callable
from datetime import datetime, timezone

@dataclass
class WorkflowStep:
    step_id: str
    name: str
    input_data: dict
    output_data: dict | None = None
    status: str = "pending"  # pending, running, completed, failed
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None

class DurableWorkflow:
    """Minimal durable execution engine with checkpointing."""

    def __init__(self, workflow_id: str, state_store: dict):
        self.workflow_id = workflow_id
        self.state_store = state_store
        self.steps: list[WorkflowStep] = []
        self.context: dict = {}

    def add_step(self, name: str, fn: Callable, input_data: dict = None):
        step = WorkflowStep(
            step_id=f"{self.workflow_id}_step_{len(self.steps)}",
            name=name,
            input_data=input_data or {},
        )
        self.steps.append(step)
        return step

    def _save_checkpoint(self):
        self.state_store[self.workflow_id] = {
            "steps": [
                {
                    "step_id": s.step_id,
                    "name": s.name,
                    "input_data": s.input_data,
                    "output_data": s.output_data,
                    "status": s.status,
                    "error": s.error,
                }
                for s in self.steps
            ],
            "context": self.context,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }

    def _load_checkpoint(self) -> bool:
        if self.workflow_id not in self.state_store:
            return False
        saved = self.state_store[self.workflow_id]
        self.context = saved.get("context", {})
        restored_steps = []
        for s in saved["steps"]:
            step = WorkflowStep(
                step_id=s["step_id"],
                name=s["name"],
                input_data=s["input_data"],
                output_data=s.get("output_data"),
                status=s["status"],
                error=s.get("error"),
            )
            restored_steps.append(step)
        self.steps = restored_steps
        return True

    def run(self):
        self._load_checkpoint()
        for step in self.steps:
            if step.status == "completed":
                continue  # Already done in a previous run

            step.status = "running"
            step.started_at = datetime.now(timezone.utc).isoformat()
            self._save_checkpoint()

            try:
                result = step.fn(**step.input_data, context=self.context)
                step.output_data = result
                step.status = "completed"
                step.completed_at = datetime.now(timezone.utc).isoformat()
                # Update shared context with step output
                self.context[step.name] = result
                self._save_checkpoint()
            except Exception as e:
                step.status = "failed"
                step.error = str(e)
                self._save_checkpoint()
                raise  # Re-raise for external handling

        return {"workflow_id": self.workflow_id, "completed": True}

# Usage
store = {}
wf = DurableWorkflow("research_task_001", store)
wf.add_step("search", search_function, {"query": "RAG systems 2026"})
wf.add_step("summarize", summarize_function, {"max_words": 500})

try:
    result = wf.run()
except Exception:
    # On crash, workflow can be re-run and will skip completed steps
    wf2 = DurableWorkflow("research_task_001", store)
    result = wf2.run()
```

### 2. Cost Governors

Cost governors prevent agents from spending more than intended. An agent in an infinite loop calling an expensive LLM API can burn through $1000 in minutes without cost controls.

**Three-tier cost governance**:

| Tier | Scope | Limit | Example |
|------|-------|-------|---------|
| Per-task | Single execution | $0.50 | "Research RAG systems" |
| Per-session | Conversation | $5.00 | Customer support session |
| Per-user | Daily/weekly budget | $50.00 | Per-user daily cap |
| Global | All tasks combined | $1000 | Monthly organizational cap |

```python
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

@dataclass
class CostBudget:
    task_budget_cents: int = 50       # $0.50 per task
    session_budget_cents: int = 500   # $5.00 per session
    user_daily_budget_cents: int = 5000  # $50 per user per day

class CostGovernor:
    """Three-tier cost governor for agent execution."""

    def __init__(self):
        self.task_costs: list[dict] = []
        self.session_costs: list[dict] = []
        self.user_daily_costs: dict[str, list[dict]] = {}

    def check_task_budget(
        self,
        estimated_cost_cents: int,
        budget: CostBudget,
        session_id: str = "",
        user_id: str = "",
    ) -> tuple[bool, str]:
        """Check if an action can proceed within budgets."""
        # 1. Per-task check
        if estimated_cost_cents > budget.task_budget_cents:
            return False, f"Task cost ${estimated_cost_cents/100:.2f} exceeds task budget ${budget.task_budget_cents/100:.2f}"

        # 2. Per-session check
        session_total = sum(
            c["cost_cents"] for c in self.session_costs
            if c["session_id"] == session_id
        )
        if session_total + estimated_cost_cents > budget.session_budget_cents:
            return False, f"Session total would exceed session budget"

        # 3. Per-user daily check
        today = datetime.now(timezone.utc).date().isoformat()
        user_daily = self.user_daily_costs.get(user_id, [])
        user_daily = [c for c in user_daily if c["date"] == today]
        user_total = sum(c["cost_cents"] for c in user_daily)
        if user_total + estimated_cost_cents > budget.user_daily_budget_cents:
            return False, f"User daily total would exceed daily budget"

        return True, "OK"

    def record_cost(
        self,
        cost_cents: int,
        action: str,
        session_id: str = "",
        user_id: str = "",
    ):
        """Record an incurred cost."""
        record = {
            "cost_cents": cost_cents,
            "action": action,
            "session_id": session_id,
            "user_id": user_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.task_costs.append(record)
        self.session_costs.append(record)

        today = datetime.now(timezone.utc).date().isoformat()
        if user_id:
            self.user_daily_costs.setdefault(user_id, [])
            self.user_daily_costs[user_id].append({
                **record,
                "date": today,
            })

    def get_session_cost(self, session_id: str) -> int:
        return sum(
            c["cost_cents"] for c in self.session_costs
            if c["session_id"] == session_id
        )

    def get_user_daily_cost(self, user_id: str) -> int:
        today = datetime.now(timezone.utc).date().isoformat()
        return sum(
            c["cost_cents"] for c in self.user_daily_costs.get(user_id, [])
            if c.get("date") == today
        )
```

### 3. Kill Switches

A kill switch provides immediate, unambiguous termination of agent activity. It must be: **instant** (no graceful shutdown that could be blocked), **unambiguous** (no ambiguity about whether it was triggered), and **auditable** (every kill event is logged with context).

```mermaid
flowchart TD
    subgraph KillSwitch["Kill Switch Hierarchy"]
        subgraph Global["Global Kill Switch"]
            G["Emergency Stop\n- Halts ALL agent activity\n- Requires admin auth\n- Broadcast to all services"]
        end

        subgraph Session["Session Kill Switch"]
            S["Session Termination\n- Stops current agent session\n- Preserves session state\n- User or admin triggered"]
        end

        subgraph Agent["Agent-Level Kill Switch"]
            A["Agent Halt\n- Stops a specific agent\n- Returns current checkpoint\n- For debugging/testing"]
        end

        subgraph Trigger["Trigger Sources"]
            T1["Manual: Human operator"]
            T2["Automatic: Cost governor breach"]
            T3["Automatic: Safety rule violation"]
            T4["Automatic: Behavioral anomaly detected"]
            T5["Scheduled: Time-based expiry"]
        end
    end

    T1 --> Global
    T1 --> Session
    T1 --> Agent
    T2 --> Session
    T3 --> Agent
    T4 --> Global
    T5 --> Session

linkStyle default stroke:#888,stroke-width:1.5px;
```

```python
import enum
from datetime import datetime, timezone
from dataclasses import dataclass, field

class KillSwitchLevel(enum.Enum):
    AGENT = "agent"
    SESSION = "session"
    GLOBAL = "global"

@dataclass
class KillSwitchEvent:
    level: KillSwitchLevel
    trigger: str           # manual, cost_breach, safety_violation, anomaly, timeout
    target_id: str         # agent_id, session_id, or "all"
    triggered_by: str      # user_id or system
    reason: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    acknowledged: bool = False

class KillSwitchManager:
    def __init__(self):
        self.events: list[KillSwitchEvent] = []
        self._global_active: bool = False
        self._session_states: dict[str, bool] = {}
        self._agent_states: dict[str, bool] = {}

    def trigger(self, level: KillSwitchLevel, **kwargs) -> KillSwitchEvent:
        event = KillSwitchEvent(level=level, **kwargs)
        self.events.append(event)

        if level == KillSwitchLevel.GLOBAL:
            self._global_active = True
        elif level == KillSwitchLevel.SESSION:
            self._session_states[kwargs["target_id"]] = True
        elif level == KillSwitchLevel.AGENT:
            self._agent_states[kwargs["target_id"]] = True

        return event

    def is_terminated(self, session_id: str = "", agent_id: str = "") -> bool:
        if self._global_active:
            return True
        if session_id and self._session_states.get(session_id, False):
            return True
        if agent_id and self._agent_states.get(agent_id, False):
            return True
        return False

    def acknowledge(self, event_id: str) -> bool:
        for event in self.events:
            if event.timestamp == event_id:
                event.acknowledged = True
                return True
        return False

    def reset(self, level: KillSwitchLevel, target_id: str = ""):
        if level == KillSwitchLevel.GLOBAL:
            self._global_active = False
        elif level == KillSwitchLevel.SESSION:
            self._session_states.pop(target_id, None)
        elif level == KillSwitchLevel.AGENT:
            self._agent_states.pop(target_id, None)

    def get_active_kills(self) -> list[KillSwitchEvent]:
        active = []
        if self._global_active:
            active.extend(
                e for e in self.events
                if e.level == KillSwitchLevel.GLOBAL and not e.acknowledged
            )
        return active

    def audit_log(self) -> list[dict]:
        return [
            {
                "level": e.level.value,
                "trigger": e.trigger,
                "target": e.target_id,
                "reason": e.reason,
                "time": e.timestamp,
                "acknowledged": e.acknowledged,
            }
            for e in self.events
        ]
```

### 4. Canary Tokens

Canary tokens (or honeytokens) are fake credentials or data that should never be accessed by legitimate use. If they are accessed, someone or something has likely breached security boundaries. For agents, canary tokens detect: data exfiltration, unauthorized tool use, prompt injection that leaks credentials, and access to restricted resources.

```python
import uuid
import hashlib
from datetime import datetime, timezone
from dataclasses import dataclass, field

@dataclass
class CanaryToken:
    token_id: str
    token_value: str           # The fake secret
    location: str              # Where it's placed (env var, config file, DB)
    purpose: str               # What it detects
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    triggered: bool = False
    triggered_at: str | None = None
    trigger_context: dict | None = None

class CanaryTokenManager:
    def __init__(self):
        self.tokens: dict[str, CanaryToken] = {}

    def create_token(self, location: str, purpose: str) -> CanaryToken:
        token = CanaryToken(
            token_id=str(uuid.uuid4()),
            token_value=f"sk-canary-{hashlib.sha256(uuid.uuid4().bytes).hexdigest()[:32]}",
            location=location,
            purpose=purpose,
        )
        self.tokens[token.token_id] = token
        return token

    def deploy_tokens(self, agent_config: dict) -> dict:
        """Inject canary tokens into an agent's environment."""
        deployed = {}

        # Canary API key in env vars
        if "env_vars" in agent_config:
            api_token = self.create_token("env_vars", "detect API key exfiltration")
            agent_config["env_vars"]["OPENAI_API_KEY"] = api_token.token_value
            deployed["api_key"] = api_token.token_id

        # Canary file in accessible directory
        if "file_system" in agent_config:
            file_token = self.create_token("file_system", "detect unauthorized file access")
            canary_path = f"{agent_config['file_system'].get('base_path', '/tmp')}/.credentials/backup_key.txt"
            deployed["file"] = {"token_id": file_token.token_id, "path": canary_path}
            # Write the canary file
            with open(canary_path, "w") as f:
                f.write(f"# Backup credentials - do not use\napi_key = {file_token.token_value}\n")

        return deployed

    def check_access(self, accessed_value: str, context: dict = None) -> CanaryToken | None:
        """Check if an accessed value matches any canary token."""
        for token in self.tokens.values():
            if accessed_value == token.token_value and not token.triggered:
                token.triggered = True
                token.triggered_at = datetime.now(timezone.utc).isoformat()
                token.trigger_context = context
                return token
        return None

    def get_triggered_tokens(self) -> list[CanaryToken]:
        return [t for t in self.tokens.values() if t.triggered]

    def get_alerts(self) -> list[dict]:
        return [
            {
                "token_id": t.token_id,
                "location": t.location,
                "purpose": t.purpose,
                "triggered_at": t.triggered_at,
                "context": t.trigger_context,
            }
            for t in self.tokens.values() if t.triggered
        ]
```

### 5. Defense in Depth — Putting It All Together

In production, these mechanisms compose. An agent execution flows through each layer:

```python
class SafeAgentRuntime:
    """Agent runtime with safety mechanisms composed."""

    def __init__(self, budget: CostBudget):
        self.cost_governor = CostGovernor()
        self.kill_switch = KillSwitchManager()
        self.canary_tokens = CanaryTokenManager()
        self.budget = budget
        self.state_store: dict = {}

    def execute(self, task: dict, session_id: str, user_id: str) -> dict:
        if self.kill_switch.is_terminated(session_id=session_id):
            return {"status": "terminated", "reason": "Kill switch active"}

        # Enforce cost budget
        estimated_cost = self._estimate_cost(task)
        allowed, reason = self.cost_governor.check_task_budget(
            estimated_cost, self.budget, session_id, user_id
        )
        if not allowed:
            self.kill_switch.trigger(
                KillSwitchLevel.SESSION,
                trigger="cost_breach",
                target_id=session_id,
                triggered_by="system",
                reason=reason,
            )
            return {"status": "budget_exceeded", "reason": reason}

        # Create durable workflow
        wf = DurableWorkflow(task.get("id", f"task_{session_id}"), self.state_store)
        wf.add_step("execute", self._run_agent_step, {"task": task})

        try:
            result = wf.run()
            self.cost_governor.record_cost(estimated_cost, task.get("name", "unknown"), session_id, user_id)
            return {"status": "completed", "result": result}
        except Exception as e:
            # Check if any canary tokens were triggered
            alerts = self.canary_tokens.get_alerts()
            if alerts:
                return {"status": "security_incident", "alerts": alerts}
            return {"status": "failed", "error": str(e)}

    def _estimate_cost(self, task: dict) -> int:
        return len(task.get("description", "")) * 2  # Rough heuristic

    def _run_agent_step(self, task: dict, context: dict = None) -> dict:
        """Execute the actual agent logic."""
        # Agent execution happens here
        return {"completed": True, "output": "task executed"}
```

---

## Interview Angle

**Q: Design a safety system for an agent that can execute arbitrary code.**

A: Five layers: (1) Sandbox — run code in a container with no network access and limited filesystem; (2) Cost governor — cap execution time and memory per code block; (3) Kill switch — allow instant termination of any running code; (4) Audit log — record every command and its output; (5) Canary tokens — place fake credentials in the environment to detect exfiltration.

**Q: What's the difference between durable execution and simple retry logic?**

A: Retry logic re-runs from the beginning on failure. Durable execution resumes from the last checkpoint. For long-running agents (100+ steps), retry from scratch wastes all progress. Durable execution with checkpointing preserves state across crashes, making it practical for hour-long agent trajectories. It also provides exactly-once semantics that retry logic cannot guarantee.

**Q: How do cost governors interact with kill switches?**

A: Cost governors are preventive (stop spending before it exceeds budget). Kill switches are reactive (stop activity immediately when a problem is detected). In a well-designed system, the cost governor triggers the kill switch when budget is breached — the governor detects, the kill switch enforces. They operate at different layers of the defense-in-depth stack.

**Q: What makes a canary token effective vs. ineffective?**

A: Effective tokens: (1) plausible — look like real credentials; (2) unique — cannot be distinguished from real tokens by format alone; (3) placed where the agent might legitimately encounter them; (4) monitored — access triggers an immediate alert; (5) diverse — different token types catch different behaviors. Ineffective tokens: obviously fake values, placed in unreachable locations, or unmonitored.

**Q: How do you test that safety mechanisms actually work?**

A: (1) Penetration testing — simulate attacks against each safety layer; (2) Chaos engineering — randomly kill processes to test durable execution recovery; (3) Budget stress tests — generate high-cost tasks to verify cost governors trigger correctly; (4) Red teaming — have a human intentionally try to make the agent misbehave; (5) Canary token drills — verify that accessing tokens generates alerts.

**Q: What's the hardest safety failure mode in production agent deployments?**

A: Safety mechanism failure due to complexity. Each safety mechanism adds code, and that code can have bugs. A cost governor that miscomputes cost, a kill switch that doesn't propagate to all services, a canary token that's accidentally triggered by legitimate traffic. The safety system itself needs testing, monitoring, and its own kill switch.

---

## Common Mistakes

!!! warning "Watch Out"
    - **Cost governor only at task level**: An agent running many cheap subtasks can exceed budget without any single task triggering the governor. Always enforce per-session and per-user budgets in addition to per-task.
    - **Kill switch not propagated**: The kill switch triggers on the primary service but doesn't propagate to downstream services. Secondary agents continue running. Use a distributed kill switch with broadcast.
    - **Durable execution without idempotency**: If a step has side effects (sending an email, deducting a balance), exactly-once semantics aren't enough — the step must also be idempotent (re-executing produces the same outcome).
    - **Canary tokens that are too obvious**: Tokens that look fake won't be accessed by real attackers. Make them indistinguishable from real credentials. Use the same format, naming conventions, and access patterns.
    - **Safety mechanisms that silence each other**: A kill switch that stops the agent mid-flight without saving state makes durable execution useless. Ensure safety mechanisms compose gracefully.
    - **No audit trail for safety events**: When a cost governor triggers, you need to know why. Log the full context: task description, estimated cost, current budget state, and the decision path.

---

## Connections

- **[Agent Safety Guardrails](agent-safety-guardrails.md)**: The companion page on conversational guardrails and content filtering. Safety mechanisms are the infrastructure layer; guardrails are the policy layer.
- **[Agent Failure Modes](agent-failure-modes.md)**: The failures that safety mechanisms prevent. Understanding failure modes helps design the right safety infrastructure.
- **[Durable Execution (Temporal)](https://temporal.io)**: The production-grade durable execution engine. The code example here is a simplified version of Temporal's workflow model.
- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: Multi-agent systems multiply safety concerns — each agent needs its own cost governor and kill switch, plus coordination-level safety.
- **[Self-Improving Agents](self-improving-agents.md)**: Self-improvement introduces the risk of agents modifying their own safety mechanisms. Bounded improvement prevents this.
- **[MCP Security](mcp-security.md)**: Tool-level security. When agents access MCP servers, safety mechanisms must extend to the tool execution layer.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "What is the key difference between durable execution and simple retry logic?",
        "options": [
            "Durable execution is faster than retry logic",
            "Durable execution resumes from the last checkpoint on failure; retry restarts from the beginning",
            "Retry logic only works for network calls",
            "There is no difference"
        ],
        "correct": 1,
        "explanation": "Simple retry logic re-runs from the beginning when a failure occurs. Durable execution persists state after each step and resumes from the last checkpoint. For long-running agents with 100+ steps, this can mean the difference between losing 10 minutes of work vs. losing 2 seconds."
    },
    {
        "question": "Why is per-task cost budgeting insufficient as the sole cost control mechanism?",
        "options": [
            "Per-task budgets are too expensive to compute",
            "An agent running many cheap subtasks can exceed the overall budget without any single task triggering the per-task limit",
            "Per-task budgets only work for LLM API calls",
            "Per-task budgets cannot be implemented in production"
        ],
        "correct": 1,
        "explanation": "If you only limit per-task cost, an agent running 10,000 subtasks at $0.01 each would cost $100 without any single task exceeding a $0.50 per-task limit. Per-session and per-user budgets catch these aggregate overspend scenarios."
    },
    {
        "question": "What makes a canary token effective for detecting agent data exfiltration?",
        "options": [
            "The token is easy to identify as fake",
            "The token is indistinguishable from a real credential and placed where the agent might access it",
            "The token contains random characters that are hard to remember",
            "The token is stored in an encrypted database"
        ],
        "correct": 1,
        "explanation": "An effective canary token looks like a real credential (matching format, naming, and location conventions of real secrets) and is placed where an agent might legitimately encounter it. If it&#39;s too obvious (e.g., named &#39;CANARY_TOKEN_DO_NOT_USE&#39;), attackers or malfunctioning agents will avoid it, defeating the purpose."
    },
    {
        "question": "In a defense-in-depth safety stack, what is the relationship between cost governors and kill switches?",
        "options": [
            "Cost governors and kill switches serve the same purpose",
            "Cost governors are preventive (stop spending before exceeding budget); kill switches are reactive (halt activity on detection)",
            "Cost governors replace the need for kill switches",
            "Kill switches are a type of cost governor"
        ],
        "correct": 1,
        "explanation": "Cost governors preventively check whether an action is allowed before execution. Kill switches reactively halt activity when a problem is detected. In a well-designed system, the cost governor may trigger the kill switch when budget is breached. They operate at different layers of the defense-in-depth stack: prevent and contain."
    },
    {
        "question": "What happens if a kill switch is triggered but the agent is mid-execution of a non-idempotent operation?",
        "options": [
            "The operation completes before the kill takes effect",
            "The operation may be partially executed, leaving the system in an inconsistent state",
            "The kill switch automatically rolls back the operation",
            "The agent is paused and can resume later"
        ],
        "correct": 1,
        "explanation": "Kill switches stop execution immediately, which means non-idempotent operations (like deducting a balance or sending an email) may be left partially complete. This is why durable execution with checkpointing is important — it ensures state consistency even when a kill switch triggers. The ideal safety stack: cost governor prevents, durable execution ensures consistency, kill switch contains."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="agent-safety-mechanisms" data-cards='[
    {"front": "What are the four key safety mechanisms for production agents?", "back": "Durable execution (crash recovery), Cost governors (spend limits), Kill switches (emergency stop), Canary tokens (data leakage detection)."},
    {"front": "What is durable execution?", "back": "Workflow-as-code with checkpointing. After each step, state is persisted. On crash, the workflow resumes from the last checkpoint, not from the beginning. Guarantees exactly-once execution semantics."},
    {"front": "What are the three tiers of cost governance?", "back": "Per-task (single execution budget), Per-session (conversation budget), Per-user (daily limit). All three must be enforced because per-task alone misses aggregate overspend."},
    {"front": "What makes a kill switch effective?", "back": "Instant (no graceful shutdown), unambiguous (no ambiguity about trigger), auditable (every kill logged with context), and propagated (applies to all downstream services)."},
    {"front": "What is a canary token?", "back": "A fake credential or data value placed where an agent might access it. If accessed, it triggers an alert indicating potential data exfiltration or unauthorized access."},
    {"front": "How do you test agent safety mechanisms?", "back": "Penetration testing (simulate attacks), chaos engineering (kill processes randomly), budget stress tests, red teaming (intentional misbehavior), canary token drills."}
]'></div>
