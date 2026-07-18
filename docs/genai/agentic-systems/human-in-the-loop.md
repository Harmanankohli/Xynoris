---
title: Human-in-the-Loop Patterns
tags:
  - genai
  - agentic-systems
  - human-in-the-loop
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Human-in-the-Loop Patterns

## TL;DR

Agents make mistakes that are expensive or irreversible — deleting files, authorizing payments, sending emails to the wrong person. Human-in-the-loop (HITL) patterns insert a person into the agent's decision loop at the right moments: approve before acting, escalate when uncertain, interrupt when things go wrong. The art is deciding *when* to pause for human input and *how* to present the context so the human can make a good decision quickly. Most production agents use tiered autonomy — low-risk actions execute automatically, medium-risk actions notify, high-risk actions pause for approval.

**Interview key**: Know the risk-tiering framework, async state persistence, and how to design human review interfaces.

???+ eli5 "🧸 Explain Like I'm 5"
    An agent that can take real actions — send emails, book meetings, delete files — needs a human safety net. Human-in-the-loop is like a good assistant who texts you "I'm about to email the whole company — is that right?" before doing something irreversible. Low-risk actions happen automatically; medium-risk ones send a notification; high-risk ones pause completely and wait for your approval.

---

## Intuition — The Autopilot Analogy

Modern aircraft have autopilots that handle most of the flying. But the autopilot doesn't decide to change altitude without telling the pilot — it highlights the proposed change, shows the reasoning, and waits for confirmation. When the autopilot encounters conditions it wasn't trained for (severe turbulence, unusual airspace), it alerts the pilot and hands over control entirely.

Your agent system is the autopilot. The human is the pilot. The question is not whether humans should be in the loop — it's *when*.

---

## How It Works

### 1. Approval Gates

The simplest HITL pattern. The agent proposes an action, the human approves or rejects it, and only then does the agent proceed.

```mermaid
sequenceDiagram
    participant A as Agent
    participant H as Human
    participant S as System

    A->>A: Prepare action proposal
    A->>H: "Propose: Send invoice for $5,000"
    Note over H: Review context, reasoning
    H->>S: Approve
    S->>A: Proceed
    A->>S: Execute action
```

Approval gates are appropriate when actions cannot be undone — payments, deletions, public posts. The human sees the proposed action plus the agent's reasoning, verifies it, and clicks approve or reject.

**Implementation concern**: The agent must serialize its state before pausing and resume later. More on this below.

### Confidence-Based Escalation Flow

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant C as Confidence Gate
    participant H as Human

    U->>A: Execute action
    A->>C: Classify confidence
    alt High confidence
        C->>A: Auto-execute
        A-->>U: Action done
    else Low confidence
        C->>H: Escalate for review
        H->>H: Evaluate context
        H->>A: Approve or reject
        A-->>U: Result
    end
```

### 2. Confidence-Based Escalation

The agent has a confidence threshold. Above it, execute autonomously. Below it, escalate to a human.

```python
from pydantic import BaseModel
from typing import Optional
import json

class EscalationDecision(BaseModel):
    confidence: float  # 0.0 to 1.0
    action: str
    reasoning: str
    escalate: bool

class AgentAction(BaseModel):
    action_type: str
    parameters: dict
    requires_approval: bool
    confidence: float

def classify_action(
    user_request: str,
    llm_client,
    confidence_threshold: float = 0.85
) -> EscalationDecision:
    response = llm_client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": (
                "Classify the action and return confidence. "
                "Escalate if confidence < threshold or action makes you uncertain."
            )},
            {"role": "user", "content": user_request},
        ],
        response_format=EscalationDecision,
    )
    return response.choices[0].message.parsed

def execute_with_escalation(user_request: str, llm_client, human_review_queue):
    decision = classify_action(user_request, llm_client)

    if decision.escalate or decision.confidence < 0.85:
        human_review_queue.add({
            "action": decision.action,
            "reasoning": decision.reasoning,
            "confidence": decision.confidence,
        })
        return "Pending human review."
    else:
        return f"Executed: {decision.action}"
```

**The confidence threshold is a tuning knob**. Set it high (0.95) for high-stakes actions, lower (0.7) for routine operations. Monitor the escalation rate — if it's too high, the agent isn't useful; too low, and mistakes slip through.

### 3. Review Queues

The agent processes a batch of items and flags uncertain ones for human review. Common in document processing, content moderation, data extraction.

```text
Agent processes 1,000 invoices:
- 950: High confidence, auto-approved
-  30: Medium confidence, queued for spot-check
-  20: Low confidence, queued for detailed review
```

The human reviews a smaller set, which trains the system over time. See Active Learning Loop below.

### 4. Active Learning Loop

The agent identifies low-confidence examples, sends them to the human for labeling, and the labeled examples improve the system. This creates a virtuous cycle: more human feedback means fewer escalations over time.

```mermaid
flowchart LR
    A[Agent] -->|Low-confidence prediction| H[Human Label]
    H -->|Labeled example| D[Training Data]
    D -->|Fine-tune or update prompt| A
    A -->|High-confidence| O[Auto-execute]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Active learning loops are most effective when the agent's accuracy measurably improves with each batch of human labels. If the model cannot learn from the feedback (e.g., it's a frozen API), skip this pattern — you're just generating busywork for the reviewer.

### 5. Interrupt and Override

The human can interrupt a running agent, see its current state, and override its next action. This is a safety-critical pattern — without it, the human is helpless until the agent finishes.

**Requirements:**
- **State snapshot**: The system shows the agent's reasoning so far, current step, and planned next actions
- **Pause capability**: The agent must support graceful interruption (check for pause signals between steps)
- **Override interface**: The human can modify the plan, change parameters, or cancel entirely

This is harder than it sounds. The agent's reasoning is distributed across multiple LLM calls. You need to maintain a plan data structure that can be inspected and modified mid-execution.

### 6. Tiered Autonomy

Different action types get different autonomy levels. This is the most practical pattern for production systems.

| Level | Name | Behavior | Example Actions |
|-------|------|----------|-----------------|
| 0 | No autonomy | All actions require human approval | Financial payments, account deletion |
| 1 | Suggest | Agent proposes, human must approve | Draft emails, code changes |
| 2 | Execute & notify | Agent acts, human is informed after | Search queries, data reads |
| 3 | Full autonomy | Agent acts independently | Logging, cache operations |

The tier is determined by risk — action type, scope, and potential cost. A read-only database query is Level 3. A write operation on production data is Level 0.

```python
from enum import Enum

class AutonomyLevel(Enum):
    NONE = 0         # All actions require approval
    SUGGEST = 1      # Propose, await approval
    NOTIFY = 2       # Execute, then notify
    FULL = 3         # Execute without notification

# Tiered permission configuration
ACTION_PERMISSIONS = {
    "send_email": {
        "level": AutonomyLevel.SUGGEST,
        "scope_restrictions": ["@company.com"],
    },
    "read_database": {
        "level": AutonomyLevel.NOTIFY,
        "scope_restrictions": ["analytics_readonly"],
    },
    "create_ticket": {
        "level": AutonomyLevel.FULL,
    },
    "delete_resource": {
        "level": AutonomyLevel.NONE,
        "escalation_contact": "oncall-engineering@company.com",
    },
}
```

---

## Implementation Concerns

### Async Workflows — State Persistence

When the agent pauses for human approval, it's not actively running. The system must serialize the agent's state, store it, and resume when the human responds.

```python
import json
import uuid
from datetime import datetime

class AgentSession:
    def __init__(self, session_id: str, state: dict):
        self.session_id = session_id
        self.state = state
        self.created_at = datetime.now()
        self.status = "pending_review"

    def serialize(self) -> dict:
        return {
            "session_id": self.session_id,
            "state": self.state,
            "created_at": self.created_at.isoformat(),
            "status": self.status,
        }

class PendingApproval(BaseModel):
    session_id: str
    proposed_action: str
    reasoning: str
    context: dict  # Full context for the reviewer
    confidence: float
    created_at: str

# Store pending approvals in a database or queue
approval_queue: list[PendingApproval] = []

def request_approval(session: AgentSession, action: str, reasoning: str, context: dict):
    approval = PendingApproval(
        session_id=session.session_id,
        proposed_action=action,
        reasoning=reasoning,
        context=context,
        confidence=session.state.get("confidence", 0.0),
        created_at=datetime.now().isoformat(),
    )
    approval_queue.append(approval)
    # Store session state to persistent storage
    persist_session(session.serialize())

def resume_after_approval(session_id: str, approved: bool):
    session_data = load_session(session_id)
    session = AgentSession(**session_data)
    if approved:
        session.status = "approved"
        # Continue agent execution
        execute_action(session, session.state["proposed_action"])
    else:
        session.status = "rejected"
        # Let the agent replan
        replan_with_feedback(session, "Action rejected by human reviewer")
```

### Context Preservation

The human reviewer needs the full picture — not just what the agent proposes, but *why*. Show the reasoning chain, the documents or data that informed it, the confidence score, and the potential downstream effects.

A good review interface includes:
- **The proposed action**: What the agent wants to do, in plain language
- **The reasoning**: The agent's chain of thought that led to this proposal
- **Supporting evidence**: Documents, database results, tool outputs
- **Confidence score**: How certain the agent is, with explanation
- **Risk assessment**: What happens if this action is wrong
- **Alternative options**: What else the agent considered

### Feedback Loops

Human corrections shouldn't be one-off fixes. They should improve the system. Log every human override — what was proposed, what was rejected, what the human chose instead. Use this data to fine-tune the agent or update its prompts.

### SLA Management

The human is the bottleneck. Track queue backlog, time-to-review, and abandonment rate. If reviewers are overwhelmed, raise the confidence threshold for autonomy. If reviews are taking too long, implement auto-approve after timeout for low-risk items.

---

## Interview Angle

**Q: How do you decide which actions require human approval?**

A: Tier by risk. Irreversible actions (payments, deletions, public posts) are Level 0 — always require approval. Reversible actions with moderate impact are Level 1 (approval) or Level 2 (notify). Read-only, low-impact actions are Level 3 (full autonomy). The tier is a configuration, not hardcoded — you tune it based on observed failure rates.

**Q: How do you handle the agent pausing for human input?**

A: Serialize the agent's full state (current plan, results so far, context window, pending actions) to a database. Store it with a session ID. When the human approves or rejects, load the state and resume from where it paused. This requires your agent framework to support state serialization — LangGraph does this naturally with its state management.

**Q: What if the human doesn't respond?**

A: Implement a timeout. For low-risk items, auto-approve after the timeout. For high-risk items, auto-reject or escalate to a backup reviewer. Log the timeout as a signal — if it happens often, the review queue is backed up and you need more reviewers or higher autonomy.

**Q: How do you present context to the human reviewer?**

A: Show the reasoning chain, supporting evidence, confidence score, risk assessment, and alternatives considered. The reviewer should not have to hunt for context — the full picture must be in one view. Think of it as a dashboard for a single decision.

**Q: What's the active learning feedback loop?**

A: Low-confidence predictions are labeled by humans, the labeled data is used to improve the model or update prompts, and over time the escalation rate drops. It works best when the model can learn from feedback — frozen API models benefit less, since you can only update prompts rather than fine-tune.

**Q: How do you handle an agent that's already executing when you need to interrupt?**

A: The agent must check for pause/interrupt signals between steps. The system shows a snapshot of current state — reasoning so far, current action, next planned actions. The human can modify the plan, change parameters, or cancel. Implementation requires the agent to be designed for interruptibility from day one — adding it after the fact is hard.

**Q: What's the cost of adding HITL to an agent?**

A: Latency increases (waiting for humans), throughput drops, and you need a review interface. The benefit is far fewer catastrophic mistakes. For most production systems, the trade-off is worth it — a fully autonomous agent that occasionally deletes production data is worse than a slightly slower one that asks first.

---

## Common Follow-Up Questions

1. **Can the same person review and approve their own agent's actions?**

   Depends on the risk. For low-risk, yes. For high-risk, require a second person (four-eyes principle).

2. **How do you test HITL workflows?**

   Simulate the human reviewer. Write automated tests that approve or reject, and verify the agent behaves correctly in both paths. Use mocks for the review interface.

3. **What about multiple humans in the loop?**

   Some workflows require multiple approvals (e.g., manager + legal). The agent collects all approvals before executing. This multiplies latency — design for it.

4. **How do you handle human errors?**

   The human can make the wrong call too. Log all review decisions, audit periodically, and allow the agent to flag unusual approvals (e.g., approving a $1M payment when the average is $5K).

5. **Does HITL prevent all agent failures?**

   No. Humans rubber-stamp approvals, miss context, or just get tired. HITL is a safety layer, not a guarantee.

---

## Common Mistakes

- **Asking for approval on every action**: Review fatigue sets in fast. Humans start rubber-stamping. Tier autonomy so only high-risk actions pause.
- **Not showing the reasoning**: Just "Agent wants to send email" is useless. Show the full chain of thought — why this recipient, why now, what evidence supports it.
- **No state persistence**: If the agent loses context during the pause, the human has to re-explain everything. Serialize the full state.
- **Sync-only design**: The human should be able to respond asynchronously. Don't block the entire system on one review.
- **Ignoring the SLA**: A backed-up review queue means the agent is effectively dead. Monitor queue depth and response times.

---

## Connections

- **Agent Architectures**: Deep Agents benefit most from HITL patterns — they run longer and have more opportunities to go wrong. See [Agent Architectures](agent-architectures.md).
- **Agent Safety Guardrails**: HITL is a guardrail pattern. Combine with budget controls and permission systems for defense in depth. See [Agent Safety Guardrails](agent-safety-guardrails.md).
- **Agent Evaluation**: HITL effectiveness should be part of agent evaluation — measure escalation rate, review accuracy, time-to-review. See [Agent Evaluation](../evaluation/agent-evaluation.md).
- **ReAct pattern**: HITL can be implemented as a tool that the agent calls: `request_approval(action, reasoning)` — the tool pauses execution until the human responds.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most important factor in deciding an action&#39;s autonomy level?", "options": ["How long the action takes to execute", "The risk level — whether the action is irreversible, expensive, or dangerous", "How many tokens the action requires", "Whether the model was trained on similar actions"], "correct": 1, "explanation": "Risk determines autonomy. Irreversible actions (payments, deletions, public posts) should require human approval. Read-only, low-impact actions can run autonomously. The autonomy tier is a configuration that you tune based on observed failure rates and action cost."}, {"question": "What must the agent do before pausing for human approval?", "options": ["Wait for the API rate limit to reset", "Log a warning to the console", "Serialize its full state so it can resume later", "Ask the model to regenerate the action"], "correct": 2, "explanation": "The agent must serialize its full state — current plan, results so far, context window, pending actions — and store it with a session ID. When the human responds, the system loads the state and resumes execution from where it paused. Without state persistence, the agent loses context and the human has to re-explain everything."}, {"question": "What is the active learning loop pattern?", "options": ["The agent continuously loops until it achieves high confidence on all actions", "Low-confidence predictions are sent to humans for labeling, and the labeled data improves the system over time", "Humans review every action and the agent learns from each approval or rejection in real-time", "The agent trains itself by generating synthetic examples of low-confidence actions"], "correct": 1, "explanation": "Active learning loops identify low-confidence examples, send them to humans for labeling, and use the labeled data to fine-tune the model or update prompts. Over time, the escalation rate drops as the system improves. This works best when the model can learn from feedback."}, {"question": "What happens when the human reviewer doesn&#39;t respond within a reasonable time?", "options": ["The action is automatically executed", "The agent should implement a timeout with different policies per risk level — auto-reject for high-risk, auto-approve for low-risk", "The agent retries the action with different parameters", "The system blocks until the human responds"], "correct": 1, "explanation": "Implement a per-action-type timeout. For low-risk items that timeout, auto-approve. For high-risk items, auto-reject or escalate to a backup reviewer. Log timeouts as a signal — frequent timeouts mean the review queue is backed up and you need more capacity or higher autonomy thresholds."}, {"question": "What is the four-eyes principle in HITL systems?", "options": ["The agent must always consider two alternative actions before deciding", "Two different humans must approve high-risk actions", "The system logs all actions twice for audit purposes", "Two agents propose actions and the human picks the better one"], "correct": 1, "explanation": "The four-eyes principle means two people must approve a high-risk action. This prevents a single compromised, tired, or mistaken reviewer from approving something catastrophic. It adds latency but is standard practice for financial transactions, security changes, and compliance-critical operations."}]'></div>


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="human-in-the-loop" data-cards='[{"front": "What are the six HITL patterns?", "back": "Approval Gates (pause for human approval before acting), Confidence-Based Escalation (agent decides when to ask), Review Queues (batch human review), Active Learning Loop (low-confidence examples improve the system), Interrupt and Override (human can stop a running agent), and Tiered Autonomy."}, {"front": "What is tiered autonomy?", "back": "Different action types get different autonomy levels based on risk: Level 0 (no autonomy, all actions require approval), Level 1 (suggest, agent proposes), Level 2 (execute and notify), and Level 3 (full autonomy, no notification)."}, {"front": "What must the agent do before pausing for human approval?", "back": "Serialize its full state — current plan, results so far, context window, and pending actions — and store it with a session ID so execution can resume exactly where it paused when the human responds."}, {"front": "What happens if the human does not respond to an approval request?", "back": "Implement a timeout: auto-approve for low-risk items, auto-reject or escalate to a backup reviewer for high-risk items. Log the timeout as a signal that the review queue is backed up."}, {"front": "What is the active learning loop pattern?", "back": "Low-confidence predictions are sent to humans for labeling, the labeled data improves the system via fine-tuning or prompt updates, and over time the escalation rate drops as the system becomes more accurate."}, {"front": "What should a good human review interface include?", "back": "The proposed action in plain language, the agent's reasoning chain, supporting evidence, confidence score, risk assessment of what happens if wrong, and alternative options considered."}, {"front": "How do you handle interrupting a running agent?", "back": "The agent checks for pause-interrupt signals between steps. The system shows the current state snapshot, and the human can modify the plan, change parameters, or cancel. Requires the agent to be designed for interruptibility from the start."}, {"front": "What is review fatigue and how do you prevent it?", "back": "When humans are asked to approve every action, they start rubber-stamping without proper review. Prevent by tiering autonomy so only high-risk actions pause for human review."}, {"front": "What is the four-eyes principle in HITL?", "back": "For high-risk actions, require a second person to approve in addition to the user — not just the user approving their own agent's actions. Standard practice for financial transactions and compliance-critical operations."}, {"front": "How do you test HITL workflows?", "back": "Simulate the human reviewer with automated tests that approve or reject, and verify the agent behaves correctly in both paths. Use mocks for the review interface and test the serialization-resume cycle."}]'></div>
