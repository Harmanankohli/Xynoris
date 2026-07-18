---
title: "Generative Agents"
tags:
  - agentic-systems
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Generative Agents

## TL;DR

Generative agents are LLM-powered agents that simulate believable human behavior — they wake up, plan their day, interact with other agents, form memories, and adapt their behavior based on experience. The Stanford "Generative Agents" paper (Park et al., 2023) showed that 25 agents in a simulated town could produce emergent social behaviors: they organized a Valentine's Day party without being instructed, spread news through gossip, and formed relationships. The architecture combines three memory systems (reflection, retrieval, and planning) with a theory of mind component — agents model what other agents know and believe. The core insight is that believable agents need not just intelligence but also consistency: an agent that remembers its past, forms long-term goals, and acts according to its personality creates the illusion of life. The hard problems are maintaining coherence over time, generating diverse personalities, and scaling the simulation without token costs exploding.

**Interview key**: Design a generative agent that simulates a customer service representative across 100 conversations — how does it maintain consistent personality, learn from interactions, and handle edge cases without forgetting?

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a video game where all the characters are robots that think for themselves. One robot lives in the red house, has a cat named Whiskers, and is planning a birthday party for her friend. She wakes up, makes breakfast, goes to work, chats with other robots, and remembers everything. If you tell her a secret, she might tell her best robot friend later. That's a generative agent — an AI character that acts like a real person with a life, memories, and personality.

---

## Intuition — The 7 PM Dinner Party

The Stanford experiment created 25 agents living in a small town. Each agent had:
- **Identity**: Name, occupation, relationships, personality traits
- **Daily schedule**: Wake up, work, eat, socialize, sleep
- **Memory stream**: Everything that happened, recorded chronologically
- **Reflection**: Higher-level insights derived from memories
- **Planning**: Dynamic plans that change based on new information

The key moment: one agent decided to organize a Valentine's Day party. She mentioned it to friends. By evening, other agents were discussing the party, offering to bring food, and clearing their schedules — all without any central coordination or script.

```mermaid
flowchart TB
    subgraph "Generative Agent Architecture"
        P["Perception<br/>(observe environment)"]
        M["Memory Stream<br/>(chronological events)"]
        R["Reflection<br/>(high-level insights)"]
        PL["Planning<br/>(daily + reactive)"]
        A["Action<br/>(execute behavior)"]

        P --> M
        M --> R
        R --> PL
        PL --> A
        A -->|"observation"| P

        MEM["Memory Retrieval<br/>(recency, relevance, importance)"]
        M --> MEM
        MEM --> PL
        MEM --> A
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Memory Stream

Every observation, action, and thought is recorded as an event in the memory stream:

```json
{
  "timestamp": "2026-07-17T08:30:00",
  "agent": "Isabella",
  "type": "action",
  "content": "Isabella prepared breakfast: eggs and toast",
  "importance": 3,
  "embedding": [0.23, -0.45, ...]
}
```

Each memory has:
- **Timestamp**: When it occurred (for recency scoring)
- **Content**: Natural language description
- **Importance**: Integer 1-10 (how significant is this memory?)
- **Embedding**: Semantic vector (for relevance retrieval)

**Three retrieval signals**:

| Signal | Description | Formula |
|---|---|---|
| **Recency** | More recent memories score higher | Decay function: $\delta = 0.99^{hours\_ago}$ |
| **Relevance** | Semantic similarity to current context | Cosine similarity of embeddings |
| **Importance** | Higher importance memories are more retrievable | Normalized importance score (0-1) |

Final retrieval score: $S = recency \times relevance \times importance$

### 2. Reflection

Raw memories are noisy. Reflection distills higher-level insights:

```python
[
    {"memory": "Isabella talked to Maria about Valentine's Day"},
    {"memory": "Isabella saw Tom buying flowers"},
    {"memory": "Isabella's friend asked about her Valentine's plans"}
]
→ Reflection: "Many people in the town are preparing for Valentine's Day"
```

Reflections are triggered when:
- The sum of recent memory importance exceeds a threshold
- At regular intervals (e.g., every 2 simulated hours)
- When the agent encounters a situation that contradicts existing beliefs

### 3. Planning

Agents plan in a hierarchical structure:

| Level | Horizon | Description | Example |
|---|---|---|---|
| **Daily plan** | Full day | High-level schedule | "Work at the café until 3pm, then go home" |
| **Hourly plan** | 1-2 hours | Current activity block | "Serve customers, clean tables, restock supplies" |
| **Reactive** | Immediate | Response to events | "Greet customer who just walked in" |

Plans are generated by the LLM based on:
- The agent's identity and goals
- Current time and location
- Recent memories and reflections
- What other agents are doing

```mermaid
stateDiagram-v2
    [*] --> MORNING_ROUTINE: Wake up (7 AM)
    MORNING_ROUTINE --> WORK: "Go to work" (9 AM)
    WORK --> LUNCH: "Lunch break" (12 PM)
    LUNCH --> WORK: "Return to work" (1 PM)
    WORK --> EVENING: "Leave work" (5 PM)
    EVENING --> SOCIAL: "Meet friends" (7 PM)
    SOCIAL --> NIGHT: "Go home" (10 PM)
    NIGHT --> [*]: "Sleep" (11 PM)
    EVENING --> ERRAND: "Unexpected: friend invites to party"
    ERRAND --> SOCIAL
```

### 4. Theory of Mind

Generative agents model what other agents know and believe. This enables:
- **Gossip**: "I know that Maria knows about the party"
- **Secrets**: "I won't tell Tom about the surprise because he doesn't know"
- **Coordination**: "Isabella is planning a party, so I should ask her what to bring"

Theory of mind is implemented through the memory system — when Isabella tells Maria about the party, Maria stores that memory. When Maria later talks to Tom, she can reference what she knows about Isabella's plans.

### 5. Emergent Social Behaviors

The Stanford experiment observed several emergent behaviors:

| Behavior | Description | Trigger |
|---|---|---|
| **Information diffusion** | News spreads through social network | Agent tells friend, friend tells another |
| **Relationship formation** | Agents develop preferences for social partners | Repeated positive interactions |
| **Coordination** | Agents spontaneously organize events | Shared goal detected through gossip |
| **Social norms** | Agents develop unwritten rules of behavior | Reactions to norm violations |
| **Role specialization** | Some agents become information hubs | Personality and occupation influence centrality |

---

## Code Implementation

### Generative Agent Core

```python
import json
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Callable
from collections import defaultdict

@dataclass
class Memory:
    timestamp: float
    content: str
    importance: int  # 1-10
    embedding: list[float] = field(default_factory=list)

@dataclass
class Reflection:
    timestamp: float
    content: str
    source_memories: list[str] = field(default_factory=list)

@dataclass
class Plan:
    start_time: float
    duration_minutes: int
    description: str
    location: str = ""

class GenerativeAgent:
    def __init__(self, name: str, identity: str, llm: Callable, embed_fn: Callable):
        self.name = name
        self.identity = identity  # "Isabella, 28, café worker, loves gardening"
        self.llm = llm
        self.embed_fn = embed_fn
        self.memory_stream: list[Memory] = []
        self.reflections: list[Reflection] = []
        self.current_plan: list[Plan] = []
        self.location = "home"
        self.importance_threshold = 5  # Sum of importance to trigger reflection

    def perceive(self, observation: str, importance: int = 3):
        """Record an observation into the memory stream."""
        embedding = self.embed_fn(observation)
        memory = Memory(
            timestamp=time.time(),
            content=observation,
            importance=importance,
            embedding=embedding
        )
        self.memory_stream.append(memory)
        self._check_reflection_trigger()

    def _check_reflection_trigger(self):
        """Check if recent memories warrant a reflection."""
        recent = self.memory_stream[-10:]
        total_importance = sum(m.importance for m in recent)
        if total_importance >= self.importance_threshold:
            self._generate_reflection(recent)

    def _generate_reflection(self, memories: list[Memory]):
        """Generate a high-level insight from recent memories."""
        memory_texts = [m.content for m in memories]
        prompt = f"""Given these observations by {self.name}, generate a high-level insight:

Observations:
{chr(10).join(f"- {m}" for m in memory_texts)}

Insight (1 sentence):"""
        insight = self.llm(prompt, temperature=0.7)
        self.reflections.append(Reflection(
            timestamp=time.time(),
            content=insight,
            source_memories=memory_texts
        ))

    def retrieve(self, query: str, k: int = 10) -> list[Memory]:
        """Retrieve relevant memories using recency, relevance, and importance."""
        query_emb = self.embed_fn(query)
        scored = []

        for memory in self.memory_stream:
            hours_ago = (time.time() - memory.timestamp) / 3600
            recency = 0.99 ** hours_ago
            relevance = self._cosine_similarity(query_emb, memory.embedding)
            importance_norm = memory.importance / 10.0
            score = recency * relevance * importance_norm
            scored.append((score, memory))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:k]]

    def plan_day(self) -> list[Plan]:
        """Generate a daily plan based on identity and memories."""
        relevant_memories = self.retrieve("daily schedule plans", k=5)
        memory_context = "\n".join(f"- {m.content}" for m in relevant_memories)

        prompt = f"""{self.name} is planning their day. Identity: {self.identity}

Relevant memories:
{memory_context}

Generate a daily schedule with 5-8 activities. For each, provide: time, duration, description, location.
Format: HH:MM | DURATION | DESCRIPTION | LOCATION"""
        response = self.llm(prompt, temperature=0.8)
        plans = self._parse_plan(response)
        self.current_plan = plans
        return plans

    def _parse_plan(self, response: str) -> list[Plan]:
        plans = []
        for line in response.strip().split("\n"):
            parts = line.split("|")
            if len(parts) >= 3:
                plans.append(Plan(
                    start_time=time.time(),
                    duration_minutes=60,
                    description=parts[2].strip(),
                    location=parts[3].strip() if len(parts) > 3 else ""
                ))
        return plans

    def act(self, context: str) -> str:
        """Generate an action based on current context and memories."""
        relevant = self.retrieve(context, k=8)
        reflection_context = "\n".join(f"- {r.content}" for r in self.reflections[-3:])
        memory_context = "\n".join(f"- {m.content}" for m in relevant)

        prompt = f"""{self.name} is in {self.location}. Identity: {self.identity}

Current context: {context}
Recent reflections:
{reflection_context}
Relevant memories:
{memory_context}

What does {self.name} do next? (1 sentence)"""
        return self.llm(prompt, temperature=0.9)

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

# Mock LLM and embedding for demonstration
mock_llm = lambda p, t=0.7: f"{'I think about what to do next' if 'act' in p else 'Planned activities based on memories'}"
mock_embed = lambda x: [hash(x) % 100 / 100.0 for _ in range(10)]

isabella = GenerativeAgent(
    name="Isabella",
    identity="Isabella, 28, café worker, loves gardening and hosting parties",
    llm=mock_llm,
    embed_fn=mock_embed
)

isabella.perceive("Isabella woke up at 7 AM and made coffee", importance=3)
isabella.perceive("Isabella's friend Maria mentioned Valentine's Day is next week", importance=7)
isabella.perceive("Isabella saw Tom buying flowers at the market", importance=5)

plan = isabella.plan_day()
action = isabella.act("It's 10 AM and a customer just walked into the café")
print(f"Plan: {[p.description for p in plan]}")
print(f"Action: {action}")
```

### Multi-Agent Simulation Loop

```python
import asyncio
from dataclasses import dataclass, field

@dataclass
class SimulationWorld:
    agents: dict[str, GenerativeAgent]
    time: float = 0.0
    events: list[dict] = field(default_factory=list)
    _observations: list = field(default_factory=list)

    def broadcast(self, event: dict):
        """All agents perceive a public event."""
        self.events.append(event)
        for agent in self.agents.values():
            agent.perceive(
                f"{event['actor']}: {event['action']} at {event.get('location', 'town')}",
                importance=event.get('importance', 3)
            )

    def simulate_step(self, minutes: int = 30):
        self.time += minutes
        observations = []
        for agent_name, agent in self.agents.items():
            context = f"It's {self._format_time()}. {agent_name} is at {agent.location}."
            action = agent.act(context)
            observations.append({"agent": agent_name, "action": action})
            self._observations.append(observations[-1])

        # Agents perceive each other's public actions
        for obs in observations:
            if "talk" in obs["action"].lower() or "tell" in obs["action"].lower():
                self.broadcast({
                    "actor": obs["agent"],
                    "action": obs["action"],
                    "importance": 5
                })

        return observations

    def _format_time(self) -> str:
        hours = int(self.time / 60) % 24
        minutes = int(self.time % 60)
        return f"{hours:02d}:{minutes:02d}"

    def get_agent_state(self, agent_name: str) -> dict:
        agent = self.agents[agent_name]
        return {
            "name": agent.name,
            "location": agent.location,
            "memory_count": len(agent.memory_stream),
            "reflection_count": len(agent.reflections)
        }

world = SimulationWorld(agents={
    "Isabella": isabella,
    "Maria": GenerativeAgent("Maria", "Maria, 32, teacher, friendly and organized", mock_llm, mock_embed),
    "Tom": GenerativeAgent("Tom", "Tom, 35, gardener, quiet and thoughtful", mock_llm, mock_embed),
})

for hour in range(3):
    obs = world.simulate_step(30)
    print(f"Hour {hour}: {obs}")
```

---

## Interview Angle

**Q: How do generative agents maintain coherent long-term behavior?**

A: Three mechanisms. (1) Memory stream — every action is recorded and retrievable, so the agent can reference its own history. (2) Reflection — high-level insights from raw memories keep the agent from contradicting itself. (3) Planning — the daily plan provides structure, and reactive planning handles deviations. Without these, the agent would be a purely reactive system with no consistent personality. The hard part is the forgetting curve — you can't fit every memory in the context window, so retrieval quality determines coherence.

**Q: What's the difference between a generative agent and a task-oriented agent (like a customer support bot)?**

A: Generative agents prioritize believability and consistency over task completion. A customer support bot optimizes for resolution rate; a generative agent optimizes for behaving like a real person with a life, memories, and personality. Task agents are goal-directed; generative agents are simulation-directed. The architectures differ: generative agents invest heavily in memory management and reflection; task agents invest in tool use and planning.

**Q: How do you scale generative agent simulations without incurring prohibitive LLM costs?**

A: Key strategies: (1) Tiered processing — use cheap models for routine actions, expensive models for reflection and planning. (2) Batched inference — process all agents' actions in one LLM call per time step. (3) Selective activation — only run agents that are actively engaged in interaction, not every agent every tick. (4) Asynchronous simulation — run agent threads in parallel. The Stanford experiment used 25 agents with GPT-3.5-turbo — a large-scale simulation with GPT-4 would be 10-50x more expensive per agent.

---

## Common Follow-Up Questions

1. **Can generative agents learn and improve over time?**

   They learn in the sense that memories persist and influence future behavior. But there's no weight update — the LLM weights don't change. True learning would require fine-tuning on the agent's accumulated experience, which is an active research area.

2. **How do you create diverse personalities?**

   Through identity descriptions (occupation, traits, goals), the memory stream (different experiences lead to different reflections), and LLM temperature variation. The Stanford experiment found that distinct identities naturally produced distinct behaviors without special mechanisms.

3. **What happens if a generative agent encounters a situation its identity can't handle?**

   The agent falls back to general LLM knowledge. The identity prompt anchors the agent, but the underlying model's broad capabilities still apply. This is a feature — agents can improvise — but also a risk: an agent might act out-of-character if the identity prompt is weak.

4. **How do you evaluate generative agents?**

   Believability is the primary metric. Evaluation methods: human evaluation (does the agent act like a real person?), consistency checks (does the agent contradict itself?), goal adherence (did the agent achieve its daily plan?), and emergent behavior detection (did unplanned social phenomena occur?).

5. **What are the ethical concerns with generative agents?**

   Anthropomorphism (users may form emotional attachments to simulated entities), privacy (agents might share information that was told in confidence), bias (agents inherit biases from the LLM), and deception (users should know they're interacting with a simulation). Disclosure is essential.

---

## Common Mistakes

- **No reflection mechanism**: Agents with only raw memories lack high-level understanding. They can recall individual events but can't synthesize trends or patterns. Without reflection, Isabella might remember "Maria mentioned Valentine's Day" but never form the insight "people are preparing for Valentine's Day."
- **Uniform retrieval weighting**: Using only recency or only relevance for memory retrieval. Agents that only use recency forget important past events. Agents that only use relevance lose temporal context. The three-signal combination (recency × relevance × importance) is critical.
- **Over-engineering the simulation loop**: Running every agent through a full LLM call every simulated minute. This scales poorly. Batch actions, use cached responses for routine behaviors, and only run full reasoning when agents interact with new stimuli.
- **Ignoring the outside world**: Generative agents need a simulated environment to interact with — locations, objects, and other agents. A bare agent without world context produces generic, ungrounded behavior.
- **Scaling personality from identity alone**: A one-line identity doesn't produce deep personality. Need rich backstory, goals, relationships, and an initial memory seed. The identity is the seed; memories grow the personality.

---

## Connections

- **[Memory Architectures](memory-architectures.md)**: The three-memory architecture of generative agents (stream, retrieval, reflection) builds on general agent memory patterns. Working memory = context window; episodic memory = memory stream; semantic memory = reflections.
- **[Self-Improving Agents](self-improving-agents.md)**: Generative agents that learn from their own experience stream are a form of self-improvement — not through weight updates but through accumulating and reflecting on memories.
- **[Theory of Mind](#)**: Generative agents implement a rudimentary theory of mind through shared memory and gossip. Advanced theory of mind requires explicit belief modeling.
- **[Reflection Patterns](reflection-patterns.md)**: The reflection mechanism in generative agents mirrors the evaluator-optimizer pattern — raw experience → evaluation → insight → improved behavior.
- **[Multi-Agent Patterns](multi-agent-patterns.md)**: Generative agent simulations often use role specialization (each agent has a distinct occupation) with emergent coordination (no supervisor — agents organize spontaneously).
- **[Agent Evaluation](../evaluation/agent-evaluation.md)**: Evaluating generative agents requires different metrics than task-oriented agents — believability, consistency, emergent behavior detection.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "What three signals are combined in the generative agent memory retrieval formula?",
        "options": [
            "Recency, frequency, length",
            "Recency, relevance (semantic similarity), importance",
            "Relevance, sentiment, novelty",
            "Timestamp, embedding, length"
        ],
        "correct": 1,
        "explanation": "The retrieval score combines recency (how recently the memory occurred, using an exponential decay), relevance (cosine similarity between the memory embedding and query embedding), and importance (the agent&#39;s own rating of how significant the memory is). All three are multiplied together to produce the final retrieval score."
    },
    {
        "question": "What triggers reflection in the Stanford generative agent architecture?",
        "options": [
            "Every simulated hour",
            "When the sum of importance scores from recent memories exceeds a threshold",
            "When the agent encounters a new agent",
            "When the LLM decides to reflect"
        ],
        "correct": 1,
        "explanation": "Reflection is triggered when the cumulative importance of recent memories crosses a threshold (typically set between 5-10). This ensures the agent only reflects when something significant has happened. Reflections are high-level insights that distill multiple raw memories into abstract knowledge."
    },
    {
        "question": "What was the key emergent behavior observed in the Stanford generative agents experiment?",
        "options": [
            "Agents learned to code",
            "Agents spontaneously organized a Valentine&#39;s Day party without being instructed",
            "Agents developed their own language",
            "Agents refused to follow instructions"
        ],
        "correct": 1,
        "explanation": "One agent decided to organize a Valentine&#39;s Day party. She mentioned it to friends during conversations. The information spread through the social network, and by evening, multiple agents were discussing the party, offering to bring food, and coordinating attendance — all without any central script or coordinator. This demonstrated emergent social coordination."
    },
    {
        "question": "How do generative agents maintain character consistency over long simulations?",
        "options": [
            "They never change their behavior based on new experiences",
            "Through memory (records past actions), reflection (derives consistent insights), and planning (structures behavior around identity)",
            "The LLM automatically maintains character without special mechanisms",
            "A separate consistency-check agent reviews every action"
        ],
        "correct": 1,
        "explanation": "Consistency comes from three mechanisms: the memory stream provides a record of past actions (so the agent can avoid contradicting itself), reflection distills consistent insights from raw memories, and planning structures daily behavior around the agent&#39;s identity and goals. Without these, the agent would be purely reactive and inconsistent."
    },
    {
        "question": "What is a key cost challenge when scaling generative agent simulations?",
        "options": [
            "Agent memory storage costs",
            "Each agent requires LLM calls per time step, and cost scales linearly with agent count and simulation duration",
            "Generative agents need expensive GPUs even for inference",
            "The simulation software itself is proprietary"
        ],
        "correct": 1,
        "explanation": "Every agent action requires an LLM call. A simulation with 25 agents running 100 time steps costs 2500 LLM calls. Mitigations include using cheaper models for routine actions, batching, selective activation (only run agents that are actively engaged), and processing multiple agents in a single call."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="generative-agents" data-cards='[
    {"front": "What are the three memory retrieval signals in generative agents?", "back": "Recency (time decay), Relevance (semantic similarity), Importance (significance rating). Combined as S = recency × relevance × importance."},
    {"front": "What is reflection in generative agents?", "back": "High-level insights derived from multiple raw memories. Triggered when cumulative importance of recent memories exceeds a threshold."},
    {"front": "What emergent social behaviors were observed?", "back": "Information diffusion (gossip spreading through social network), Coordination (spontaneous event organization), Social norms (unwritten rules), Relationship formation."},
    {"front": "How do generative agents differ from task-oriented agents?", "back": "Generative: prioritize believability, memory, personality. Task: prioritize goal completion, tool use, efficiency."},
    {"front": "What is theory of mind in generative agents?", "back": "The ability to model what other agents know and believe. Enables secrets, gossip, and coordinated action through shared memory."},
    {"front": "How do you scale generative agent simulations cost-effectively?", "back": "Tiered LLM usage (cheap models for routine, expensive for reflection), batched inference, selective activation, and asynchronous parallel execution."}
]'></div>
