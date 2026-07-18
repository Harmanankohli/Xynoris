---
title: "Shared Memory and Consensus"
tags:
  - agentic-systems
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Shared Memory and Consensus

## TL;DR

Multi-agent systems need shared state to coordinate. **Blackboard systems** provide a shared memory space where agents post and read information — a central repository with no direct agent-to-agent communication. **Consensus protocols** ensure agents agree on shared state despite failures, latency, and disagreements. **Byzantine Fault Tolerance (BFT)** extends consensus to handle arbitrary (malicious or buggy) agent behavior — critical when agents from different organizations interact. The key trade-off is consistency vs. availability: strong consensus (Paxos, Raft, BFT) guarantees agreement but adds latency; weaker coordination (vector clocks, CRDTs) allows faster operation but may expose temporary inconsistencies. For LLM agent systems, shared memory also includes the semantic layer — agents don't just agree on values; they must agree on interpretations of fuzzy, natural-language state.

**Interview key**: Design a shared memory system for agents that collaboratively edit a document — how do they avoid conflicts, resolve disagreements, and recover from agent crashes?

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a group of kids drawing one big picture together. If they all draw at the same time on the same paper, they'll bump elbows and mess up each other's drawings. So they use a whiteboard — each kid writes their part, and when there's a conflict (two kids want the same space), they vote or a teacher decides. Shared memory and consensus is the whiteboard and the voting rules for a group of AI agents working together.

---

## Intuition — The Whiteboard Analogy

A group of engineers debugging a production outage gathers around a whiteboard. Each engineer contributes information:
- **SRE**: "Latency spiked at 10:03 UTC"
- **Backend**: "We deployed a new cache layer at 10:00"
- **Database**: "Connection pool is exhausted"

They don't message each other directly — they write on the whiteboard (shared memory). When information conflicts ("The deploy caused the issue" vs. "The database caused the issue"), they debate and reach consensus (what actually happened? what to fix first?).

```mermaid
flowchart TB
    subgraph "Blackboard System"
        BB["Blackboard<br/>(Shared Memory)"]
        A1["Agent A<br/>(SRE)"] -->|"writes latency data"| BB
        A2["Agent B<br/>(Backend)"] -->|"writes deploy info"| BB
        A3["Agent C<br/>(Database)"] -->|"writes pool status"| BB
        BB -->|"reads all data"| A4["Agent D<br/>(Coordinator)"]

        A4 -->|"proposes diagnosis"| CONSENSUS{Consensus}
        CONSENSUS -->|"agreed"| ACTION["Escalate and fix"]
        CONSENSUS -->|"disagreed"| DEBATE["More evidence needed"]
        DEBATE --> BB
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Blackboard Systems

The blackboard pattern has three components:

- **Blackboard**: A shared data store that holds the current state of the problem
- **Knowledge Sources (KS)**: Agents that read from and write to the blackboard
- **Controller**: Manages which KS executes when and resolves conflicts

```mermaid
sequenceDiagram
    participant C as Controller
    participant BB as Blackboard
    participant KS1 as Knowledge Source A
    participant KS2 as Knowledge Source B
    participant KS3 as Knowledge Source C

    C->>BB: Initialize with problem
    C->>KS1: Evaluate if you can contribute
    KS1-->>C: "I can solve subtask 1"
    C->>KS1: Execute
    KS1->>BB: Write result for subtask 1
    C->>KS2: Evaluate
    KS2-->>C: "I can solve subtask 2"
    C->>KS2: Execute
    KS2->>BB: Write result for subtask 2
    C->>KS3: Evaluate (can use results from KS1, KS2)
    KS3-->>C: "I can synthesize final answer"
    C->>KS3: Execute
    KS3->>BB: Write final answer
    C->>C: Problem solved
```

**Blackboard data structure**:

```python
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable

class EntryStatus(str, Enum):
    PROPOSED = "proposed"
    VERIFIED = "verified"
    CONFLICTED = "conflicted"
    RESOLVED = "resolved"

@dataclass
class BlackboardEntry:
    key: str
    value: Any
    agent_id: str
    timestamp: datetime
    status: EntryStatus = EntryStatus.PROPOSED
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)

class Blackboard:
    def __init__(self):
        self._entries: dict[str, list[BlackboardEntry]] = {}
        self._listeners: dict[str, list[Callable]] = {}

    def write(self, entry: BlackboardEntry):
        if entry.key not in self._entries:
            self._entries[entry.key] = []
        self._entries[entry.key].append(entry)
        self._notify(entry.key, entry)

    def read(self, key: str) -> list[BlackboardEntry]:
        return self._entries.get(key, [])

    def read_latest(self, key: str) -> BlackboardEntry | None:
        entries = self._entries.get(key, [])
        return max(entries, key=lambda e: e.timestamp) if entries else None

    def read_resolved(self, key: str) -> BlackboardEntry | None:
        entries = [e for e in self._entries.get(key, []) if e.status == EntryStatus.RESOLVED]
        return max(entries, key=lambda e: e.timestamp) if entries else None

    def resolve_conflict(self, key: str, resolver: Callable[[list[BlackboardEntry]], BlackboardEntry]):
        conflicted = [e for e in self._entries.get(key, []) if e.status == EntryStatus.CONFLICTED]
        if len(conflicted) >= 2:
            resolved = resolver(conflicted)
            self.write(resolved)

    def subscribe(self, key: str, callback: Callable):
        self._listeners.setdefault(key, []).append(callback)

    def _notify(self, key: str, entry: BlackboardEntry):
        for cb in self._listeners.get(key, []):
            cb(entry)
```

### 2. Consensus Protocols for Agents

Agents need to agree on shared state. Three levels of consensus:

| Protocol | Guarantee | Latency | Fault Tolerance | Use Case |
|---|---|---|---|---|
| **Paxos / Raft** | Strong consistency | Medium | Crash faults only | Shared ledger, leader election |
| **PBFT** (Practical BFT) | Strong consistency | High | Byzantine faults | Cross-org agent coordination |
| **Voting / Quorum** | Weak consistency | Low | Application-dependent | LLM agent consensus on answers |
| **Vector Clocks** | Eventual consistency | Very low | N/A (no agreement) | Optimistic collaboration |
| **CRDTs** (Conflict-free Replicated Data Types) | Eventual consistency | Very low | Network partitions | Collaborative editing |

**Voting-based consensus for LLM agents**:

```mermaid
flowchart TD
    P[Proposal] --> V1[Voter Agent 1]
    P --> V2[Voter Agent 2]
    P --> V3[Voter Agent 3]
    P --> VN[Voter Agent N]

    V1 -->|"Approve/Reject"| COUNT{Tally}
    V2 --> COUNT
    V3 --> COUNT
    VN --> COUNT

    COUNT -->|"≥ threshold approve"| ACCEPT["Accepted"]
    COUNT -->|"< threshold approve"| REJECT["Rejected / Revision"]
    REJECT -->|"Revised proposal"| P

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 3. Byzantine Fault Tolerance for Agents

Byzantine faults are the hardest class — agents that are actively malicious or buggy. They might:
- Send conflicting information to different agents
- Vote both yes and no on the same proposal
- Delay messages selectively
- Collude with other faulty agents

**PBFT consensus** works through a three-phase protocol:

```mermaid
sequenceDiagram
    participant C as Client
    participant P as Primary Agent
    participant R1 as Replica 1
    participant R2 as Replica 2
    participant R3 as Replica 3

    C->>P: Request
    P->>R1: Pre-Prepare
    P->>R2: Pre-Prepare
    P->>R3: Pre-Prepare
    R1->>P: Prepare
    R2->>P: Prepare
    R3->>P: Prepare
    P->>R1: Commit (after 2f+1 Prepare)
    P->>R2: Commit
    P->>R3: Commit
    R1->>P: Commit Reply
    R2->>P: Commit Reply
    R3->>P: Commit Reply
    P->>C: Reply (after 2f+1 Commit)
```

For agent systems with N agents, PBFT tolerates up to f = floor((N-1)/3) Byzantine agents. So a 7-agent system tolerates 2 faulty agents. This is the standard for cross-organizational agent coordination where you can't trust all participants.

**Simpler alternative — Federated Byzantine Agreement (FBA)**: Each agent chooses a set of agents it trusts. Agreement is reached when sufficiently many trusted agents agree. Used by the Stellar network. Lower latency than PBFT but weaker guarantees.

### 4. CRDTs for Collaborative Agent State

CRDTs (Conflict-free Replicated Data Types) let multiple agents modify shared state concurrently without conflicts. Every replica can be updated independently, and replicas automatically converge when they synchronize.

| CRDT Type | What It Does | Example for Agents |
|---|---|---|
| **G-Counter** (Grow-only Counter) | Increment-only counter | Total tasks completed |
| **PN-Counter** (Positive-Negative) | Increment and decrement | Current task queue size |
| **G-Set** (Grow-only Set) | Add-only set | Known agent registry |
| **2P-Set** (Two-Phase Set) | Add and remove set | Completed tasks (add when done, remove from pending) |
| **LWW-Register** (Last-Writer-Wins) | Last write wins | Agent status (online/offline) |
| **Map CRDT** | Nested CRDT map | Agent configuration parameters |

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class GCounter:
    """Grow-only counter CRDT. Only supports increment."""
    values: dict[str, int] = field(default_factory=dict)

    def increment(self, agent_id: str, amount: int = 1):
        self.values[agent_id] = self.values.get(agent_id, 0) + amount

    def value(self) -> int:
        return sum(self.values.values())

    def merge(self, other: 'GCounter'):
        all_ids = set(self.values.keys()) | set(other.values.keys())
        for agent_id in all_ids:
            self.values[agent_id] = max(
                self.values.get(agent_id, 0),
                other.values.get(agent_id, 0)
            )

@dataclass
class LWWRegister:
    """Last-Writer-Wins register CRDT."""
    value: Any = None
    timestamp: float = 0.0
    agent_id: str = ""

    def set(self, new_value: Any, agent_id: str, timestamp: float | None = None):
        import time
        ts = timestamp or time.time()
        if ts > self.timestamp:
            self.value = new_value
            self.timestamp = ts
            self.agent_id = agent_id

    def merge(self, other: 'LWWRegister'):
        if other.timestamp > self.timestamp:
            self.value = other.value
            self.timestamp = other.timestamp
            self.agent_id = other.agent_id
```

---

## Code Implementation

### Blackboard with Conflict Resolution

```python
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

@dataclass
class BlackboardEntry:
    key: str
    value: Any
    agent_id: str
    id: str = ""
    timestamp: float = 0.0
    status: str = "proposed"  # proposed, verified, conflicted, resolved

    def __post_init__(self):
        self.id = self.id or str(uuid.uuid4())
        self.timestamp = self.timestamp or time.time()

class BlackboardSystem:
    def __init__(self):
        self.entries: dict[str, list[BlackboardEntry]] = {}
        self.conflict_resolvers: dict[str, callable] = {}

    def post(self, entry: BlackboardEntry):
        self.entries.setdefault(entry.key, []).append(entry)
        self._detect_conflicts(entry.key)

    def read(self, key: str, status: str | None = None) -> list[BlackboardEntry]:
        entries = self.entries.get(key, [])
        if status:
            entries = [e for e in entries if e.status == status]
        return sorted(entries, key=lambda e: e.timestamp, reverse=True)

    def read_latest_resolved(self, key: str) -> BlackboardEntry | None:
        entries = [e for e in self.entries.get(key, []) if e.status == "resolved"]
        return max(entries, key=lambda e: e.timestamp) if entries else None

    def register_resolver(self, key: str, resolver: callable):
        self.conflict_resolvers[key] = resolver

    def _detect_conflicts(self, key: str):
        entries = self.entries.get(key, [])
        unresolved = [e for e in entries if e.status in ("proposed", "conflicted")]
        if len(unresolved) < 2:
            return

        # Mark as conflicted
        for e in unresolved:
            if e.status != "conflicted":
                e.status = "conflicted"

        # Resolve if resolver exists
        if key in self.conflict_resolvers:
            resolved = self.conflict_resolvers[key](unresolved)
            resolved.status = "resolved"
            self.entries.setdefault(key, []).append(resolved)

def llm_conflict_resolver(entries: list[BlackboardEntry]) -> BlackboardEntry:
    """Use LLM to resolve semantic conflicts between agent proposals."""
    conflict_prompt = "Resolve this conflict. Choose the best answer:\n" + \
        "\n".join(f"Agent {e.agent_id}: {e.value}" for e in entries)
    # best_answer = call_llm(conflict_prompt)
    best_answer = entries[0].value  # mock
    return BlackboardEntry(
        key=entries[0].key,
        value=best_answer,
        agent_id="resolver-llm",
        status="resolved"
    )

blackboard = BlackboardSystem()
blackboard.register_resolver("diagnosis", llm_conflict_resolver)

agent_1 = BlackboardEntry(key="diagnosis", value="Cache layer regression", agent_id="agent-backend")
agent_2 = BlackboardEntry(key="diagnosis", value="Database connection pool exhaustion", agent_id="agent-db")

blackboard.post(agent_1)
blackboard.post(agent_2)

resolved = blackboard.read_latest_resolved("diagnosis")
print(f"Resolved diagnosis: {resolved.value}")
```

### Raft-Inspired Leader Election for Agents

```python
import random
import time
from enum import Enum
from dataclasses import dataclass, field

class Role(str, Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"

@dataclass
class RaftAgent:
    agent_id: str
    role: Role = Role.FOLLOWER
    current_term: int = 0
    voted_for: str | None = None
    votes_received: int = 0
    election_timeout: float = 0.0
    heartbeat_interval: float = 1.0
    peers: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.reset_election_timeout()

    def reset_election_timeout(self):
        self.election_timeout = random.uniform(1.5, 3.0)

    def start_election(self):
        self.role = Role.CANDIDATE
        self.current_term += 1
        self.voted_for = self.agent_id
        self.votes_received = 1
        print(f"[Term {self.current_term}] {self.agent_id}: Starting election")

    def request_vote(self, candidate_id: str, candidate_term: int) -> bool:
        if candidate_term > self.current_term:
            self.current_term = candidate_term
            self.role = Role.FOLLOWER
            self.voted_for = None
        if candidate_term >= self.current_term and self.voted_for is None:
            self.voted_for = candidate_id
            self.reset_election_timeout()
            return True
        return False

    def receive_vote(self):
        self.votes_received += 1
        majority = len(self.peers) // 2 + 1
        if self.votes_received >= majority and self.role == Role.CANDIDATE:
            self.role = Role.LEADER
            print(f"[Term {self.current_term}] {self.agent_id}: Elected leader")
            return True
        return False

    def receive_heartbeat(self, leader_id: str, leader_term: int):
        if leader_term >= self.current_term:
            self.current_term = leader_term
            self.role = Role.FOLLOWER
            self.voted_for = None
            self.reset_election_timeout()
            print(f"[Term {self.current_term}] {self.agent_id}: Heartbeat from {leader_id}")

agents = [RaftAgent(agent_id=f"agent-{i}", peers=["agent-0", "agent-1", "agent-2"]) for i in range(3)]

# Simulate leader election
agents[0].start_election()
for agent in agents[1:]:
    if agent.request_vote("agent-0", agents[0].current_term):
        agents[0].receive_vote()
```

---

## Interview Angle

**Q: When would you use a blackboard system vs. direct agent-to-agent communication?**

A: Blackboard is better when: (1) agents are heterogeneous (different orgs, different frameworks) and can't agree on a messaging protocol, (2) the coordination is opportunistic — agents contribute when they have something useful, (3) you need an audit trail of all state changes. Direct messaging is better when: (1) you need low latency, (2) the communication pattern is point-to-point and well-defined, (3) agents need to maintain private state that shouldn't be visible to the whole system.

**Q: Why is Byzantine fault tolerance relevant for LLM agent systems?**

A: When agents from different organizations interact, you can't trust all of them. An agent might have bugs, be compromised, or be deliberately malicious. BFT ensures the system reaches agreement despite up to 1/3 of agents behaving arbitrarily. For example, in a multi-agent trading system, one agent might try to submit conflicting orders to different exchanges. BFT detects and prevents this.

**Q: How does semantic consensus differ from value consensus?**

A: Value consensus is about agreeing on a number or string (e.g., "the temperature is 72°F"). Semantic consensus is about agreeing on the interpretation of fuzzy, natural-language information (e.g., "is this code review 'approved' or 'needs changes'?"). For LLM agents, semantic consensus is harder because the same fact can be expressed differently by different agents. Techniques include: using LLM-as-Judge to evaluate equivalence, requiring structured output schemas, and maintaining a shared ontology.

---

## Common Follow-Up Questions

1. **What's the difference between strong and eventual consistency for agents?**

   Strong consistency (Paxos, Raft): all agents see the same state at the same time. Higher latency but no conflicts. Eventual consistency (CRDTs, vector clocks): agents may see different states temporarily but converge over time. Lower latency but requires conflict resolution. Use strong consistency for critical state (balance, ownership); eventual for non-critical (status, preferences).

2. **How many Byzantine agents can a system tolerate?**

   PBFT tolerates up to f = floor((N-1)/3) Byzantine agents. So N=4 tolerates 1, N=7 tolerates 2, N=10 tolerates 3. The 1/3 threshold is a fundamental limit for BFT systems.

3. **What's a practical example of CRDTs in agent systems?**

   A shared to-do list that multiple agents modify. Each agent adds/deletes items locally. When they sync, CRDT merge rules ensure the list converges — no items are lost, no conflicts to resolve. The list may temporarily show different states on different agents, but eventually all agents agree.

4. **How do you handle an agent that refuses to accept consensus?**

   Force view change: the other agents vote to replace the primary agent. If the faulty agent is the minority, the system can proceed without it. If it causes persistent disruption, remove it from the consensus group and escalate to human operator.

5. **When would you use a coordinator vs. distributed consensus?**

   A single coordinator (controller in blackboard, leader in Raft) is simpler but is a single point of failure and bottleneck. Distributed consensus (PBFT, FBA) is more robust but 3-10x slower. Use a coordinator when the system is trusted and failure-tolerant; use distributed consensus when you need resilience against malicious participants.

---

## Common Mistakes

- **Using strong consensus when eventual consistency suffices**: Latency is the enemy of agent systems. If agents can tolerate temporary inconsistency — like which agent last updated a status flag — use CRDTs or vector clocks instead of Raft. Strong consensus should be reserved for safety-critical state.
- **Blackboard without schema**: Agents write arbitrary data in different formats. The blackboard becomes a data swamp. Define schemas (JSON Schema, Pydantic) for each key domain and validate on write.
- **Ignoring stale reads**: An agent reads the blackboard, makes a decision based on that read, but by the time it acts, the state has changed. Mitigate with optimistic locking (version numbers) or compare-and-swap semantics.
- **No access control**: Every agent reads everything. Sensitive data (user PII, API keys) leaks to agents that don't need it. Implement key-level access control: which agents can read/write which blackboard keys.
- **PBFT for 3 agents**: PBFT requires N > 3f agents to tolerate f Byzantine faults. For 3 agents, you can tolerate 0 Byzantine faults — you might as well use a simpler protocol.

---

## Connections

- **[Multi-Agent Communication](multi-agent-communication.md)**: Shared memory is an alternative communication topology to message passing. Blackboard systems replace direct agent-to-agent messages with shared state.
- **[Multi-Agent Patterns](multi-agent-patterns.md)**: The blackboard pattern is an architectural pattern for multi-agent coordination. It complements supervisor and debate patterns.
- **[Swarm Architectures](swarm-architectures.md)**: Swarm agents share information through an arena — a form of shared memory with lightweight consensus (voting).
- **[Memory Architectures](memory-architectures.md)**: The blackboard is a form of shared working memory for agents. Memory architectures for single agents extend to shared memory for multi-agent systems.
- **[Agent Safety Guardrails](agent-safety-guardrails.md)**: BFT is a safety mechanism at the consensus layer — it prevents faulty agents from corrupting shared state.
- **[Multi-Agent Evaluation](multi-agent-evaluation.md)**: Shared memory systems need evaluation metrics for consistency (do agents agree?), convergence (how fast?), and correctness (is the agreed state accurate?).

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "What is the key difference between a blackboard system and direct messaging?",
        "options": [
            "Blackboard is faster than direct messaging",
            "Blackboard uses shared memory that all agents read/write; direct messaging sends point-to-point messages between specific agents",
            "Blackboard requires a central coordinator; direct messaging is fully distributed",
            "There is no difference"
        ],
        "correct": 1,
        "explanation": "In a blackboard system, agents communicate indirectly through a shared data store — Agent A writes, Agent B reads later. In direct messaging, Agent A sends a message specifically to Agent B. Blackboard decouples agents in time and space but introduces the blackboard as a central point."
    },
    {
        "question": "How many Byzantine agent failures can a 7-agent PBFT system tolerate?",
        "options": [
            "3",
            "2",
            "1",
            "4"
        ],
        "correct": 1,
        "explanation": "PBFT tolerates up to f = floor((N-1)/3) Byzantine faulty agents. For N = 7, floor((7-1)/3) = floor(6/3) = 2. So a 7-agent system can tolerate 2 agents being arbitrarily malicious or buggy. The 1/3 threshold is a fundamental limit for BFT systems."
    },
    {
        "question": "Which CRDT should you use for a shared counter that both increments and decrements?",
        "options": [
            "G-Counter (Grow-only Counter)",
            "PN-Counter (Positive-Negative Counter)",
            "LWW-Register (Last-Writer-Wins Register)",
            "G-Set (Grow-only Set)"
        ],
        "correct": 1,
        "explanation": "G-Counter only supports increments — you cannot decrement. A PN-Counter uses two G-Counters internally: one for increments (P) and one for decrements (N). The total is P - N. This supports both increase and decrease operations while maintaining CRDT convergence guarantees."
    },
    {
        "question": "What problem do CRDTs solve that consensus protocols don&#39;t?",
        "options": [
            "CRDTs are faster than consensus protocols",
            "CRDTs allow offline updates — each agent can modify state independently without coordinating, and replicas converge automatically on sync",
            "CRDTs prevent all conflicts while consensus protocols allow conflicts",
            "CRDTs work with any number of agents; consensus protocols have size limits"
        ],
        "correct": 1,
        "explanation": "CRDTs enable optimistic concurrent updates without coordination. Each agent can modify its local replica even when disconnected. When replicas sync, mathematical merge rules guarantee convergence to the same state. Consensus protocols require active coordination — agents must communicate before committing a change."
    },
    {
        "question": "In a blackboard system, who resolves conflicts when two agents write conflicting information to the same key?",
        "options": [
            "The agents resolve conflicts through direct negotiation",
            "The blackboard controller or a registered conflict resolver function resolves based on application logic",
            "The last writer always wins",
            "Conflicts are ignored and both values are kept"
        ],
        "correct": 1,
        "explanation": "The blackboard controller applies a conflict resolution strategy. This could be a registered resolver function (e.g., LLM-as-Judge for semantic conflicts), a simple policy (last-writer-wins), or a domain-specific rule. The resolver produces a single resolved entry that replaces the conflicting ones."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="shared-memory-consensus" data-cards='[
    {"front": "What is a blackboard system?", "back": "Shared memory space where agents post and read information. No direct agent-to-agent communication. Controller manages access and resolves conflicts."},
    {"front": "What three levels of consensus exist for agent systems?", "back": "Strong consensus (Paxos, Raft, PBFT — guaranteed agreement, high latency), Weak consensus (voting, quorum — probabilistic agreement, moderate latency), No consensus (CRDTs — eventual convergence, no coordination)."},
    {"front": "What is Byzantine fault tolerance?", "back": "System reaches agreement despite agents that behave arbitrarily (malicious, buggy, or inconsistent). PBFT tolerates up to floor((N-1)/3) Byzantine agents."},
    {"front": "When should you use CRDTs vs. Raft?", "back": "CRDTs: non-critical state, offline updates, temporary inconsistency acceptable. Raft: critical state, strong consistency required, all agents online."},
    {"front": "What is semantic consensus for LLM agents?", "back": "Agents agree on the interpretation of natural-language state, not just values. Uses LLM-as-Judge, structured output schemas, and shared ontologies."},
    {"front": "What are the three components of a blackboard system?", "back": "Blackboard (shared data store), Knowledge Sources (agents that read/write), Controller (manages execution order and conflict resolution)."}
]'></div>
