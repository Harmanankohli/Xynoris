---
title: "Sleep-Time Compute"
tags:
  - agentic-systems
  - memory
  - background-processing
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Sleep-Time Compute

## TL;DR

Agents don't always need to respond instantly. Sleep-time compute processes work during the agent's idle periods — consolidating memories, updating knowledge bases, training skill libraries, and resolving deferred tasks. This mirrors how biological brains consolidate short-term memories into long-term storage during sleep. Three patterns dominate: **memory consolidation** (summarize, deduplicate, and re-index episodic memories), **background reasoning** (explore alternative paths the agent didn't take), and **scheduled maintenance** (update knowledge bases, retrain embeddings, prune stale data). The key insight: idle time is a free compute budget. An agent that runs 24/7 may have 16+ hours of idle time per day — using it for background processing can dramatically improve the agent's performance without increasing response latency.

**Interview key**: Design sleep-time processing pipelines, compare online vs. offline memory consolidation, and discuss the scheduling trade-offs.

???+ eli5 "🧸 Explain Like I'm 5"
    When you sleep at night, your brain doesn't just switch off. It replays the day's memories, decides which to keep, and links new facts to things you already know. Agent sleep-time compute does the same thing. When the agent isn't talking to anyone, it looks through its recent conversations, summarizes what it learned, fixes mistakes in its memory, and practices skills. By morning, it's smarter than it was the day before — without making anyone wait.

---

## Intuition — The Night Cleaner Analogy

Imagine a busy store. During the day, staff help customers (the agent responds to user requests). At night, the cleaning crew comes in: they mop the floors (consolidate memories), restock shelves (update knowledge bases), fix broken displays (resolve contradictions), and take inventory (re-index). The store is ready for the next day without any disruption to customers.

Sleep-time compute is the same: the agent works in two modes. **Online mode** serves the user with minimal latency. **Offline mode** runs during idle periods on background tasks that don't need real-time interaction.

```mermaid
flowchart TD
    subgraph Online["Online Mode (Interactive)"]
        U[User Request] --> Resp[Agent Responds]
        Resp --> Log[Log Interaction]
        Log --> Check{Idle?}
    end

    subgraph Offline["Offline Mode (Sleep-Time)"]
        Check -->|Yes| Schedule[Schedule Background Tasks]
        Schedule --> Consolidate[Consolidate Memories]
        Schedule --> Dedup[Deduplicate Archive]
        Schedule --> ReIndex[Re-Index Vector DB]
        Schedule --> Train[Train Skill Library]
        Schedule --> Verify[Verify Factual Consistency]
    end

    Offline -->|Idle continues| Deep[Deep Processing]
    Offline -->|User returns| Online

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Memory Consolidation

During online operation, the agent logs raw interactions — every message, tool call, and result. These are noisy, redundant, and unstructured. Sleep-time consolidation processes them:

- **Extract facts**: Run the conversation through an extraction LLM: "Josh prefers Python, working on migration project, deadline next Friday."
- **Deduplicate**: If the same fact appears 10 times, store it once with frequency metadata.
- **Link to existing knowledge**: Connect new facts to existing graph nodes. "Josh's project" links to existing "Database Migration" concept.
- **Summarize episodic clusters**: Group related conversations into episodic summaries.

```python
def consolidate_memories(raw_logs: list) -> dict:
    facts = []
    for log in raw_logs:
        extracted = extract_facts_llm(log["text"])
        facts.extend(extracted)

    # Deduplicate by semantic similarity
    unique_facts = []
    for fact in facts:
        if not any(similar(fact, existing) for existing in unique_facts):
            unique_facts.append(fact)

    # Link to existing knowledge graph
    knowledge_graph = update_graph(unique_facts)

    return knowledge_graph
```

### 2. Memory Blocks

Memory blocks (Wu et al., 2024) introduce a structured sleep-time mechanism where the agent writes compact "memory blocks" — self-contained units of knowledge, experience, or behavior. Each block has a header (type, timestamp, importance), body (content), and embedding for retrieval.

During sleep, the agent:
1. **Creates new blocks** from recent experiences.
2. **Merges related blocks** into higher-level abstractions.
3. **Deprecates stale blocks** (importance decay).
4. **Re-ranks priority** so retrieval targets the most valuable blocks.

```text
Memory Block: #experience
  type: code_pattern
  context: "When paginating API results with cursor-based pagination"
  solution: "Pass the 'after' parameter from the response's endCursor"
  importance: 0.75
  linked_to: ["api_patterns", "graphql_pagination"]
  created: 2026-07-15
  last_accessed: 2026-07-17
```

### 3. Background Reasoning

Some reasoning tasks benefit from extended processing that would be too slow during online interaction:

- **Alternative path evaluation**: "I answered the user's question about approach A. During sleep, I'll explore whether approach B would have been better. If so, I'll proactively suggest it."
- **Contradiction detection**: Scan all stored facts for contradictions: "Yesterday I said the API rate limit is 100 req/s. Today I used 200 req/s successfully. Which is correct?"
- **Planning ahead**: For recurring tasks (daily standup summaries, weekly reports), the agent can pre-compute drafts during idle time.

### 4. Scheduling

Not all sleep-time tasks are equal. Schedule by urgency and estimated compute cost:

| Priority | Task | Frequency | Cost |
|---|---|---|---|
| P0 | Memory consolidation | Every idle cycle | Low |
| P1 | Deduplication | Every 10 conversations | Medium |
| P2 | Re-indexing | Daily | High |
| P3 | Background reasoning | Weekly | Very high |
| P4 | Training skill libraries | On skill acquisition | Variable |

---

## Key Equations

### Online-Offline Compute Budget

The effective compute available to an agent over a 24-hour period:

$$C_{\text{total}} = \underbrace{C_{\text{online}} \cdot T_{\text{active}}}_{\text{Interactive}} + \underbrace{C_{\text{offline}} \cdot T_{\text{idle}}}_{\text{Sleep-time}}$$

<!-- eli5-skip: explained in prose above -->

Read this as: total compute is the product of per-second compute rate and time spent in each mode.

| Symbol | Meaning |
|---|---|
| $C_{\text{online}}$ | Compute per second during online interaction |
| $T_{\text{active}}$ | Hours per day the agent is actively responding |
| $C_{\text{offline}}$ | Compute per second during idle (typically lower cost tier) |
| $T_{\text{idle}}$ | Hours per day the agent is idle |

**Mini-example:** Agent is active 6 hrs/day, idle 18 hrs/day. Online uses GPT-4o at $0.01/sec. Offline uses GPT-4o-mini at $0.001/sec. Daily compute: $6 \times 3600 \times 0.01 + 18 \times 3600 \times 0.001 = 216 + 64.8 = \$280.80$. Over half the compute happens during sleep time.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a robot that works 6 hours a day answering questions and sleeps 18 hours. When it's awake, it thinks fast but uses expensive brain power. When it's sleeping, it thinks slowly using cheap brain power. Over a whole day, it actually does more thinking during sleep because it sleeps so long. The sleep thinking costs less per minute but adds up to real improvements.

### Consolidation Value

The value gained from consolidating a batch of $N$ memories:

$$V(N) = \sum_{i=1}^{N} (u_i \cdot r_i) - C_{\text{consolidate}}$$

<!-- eli5-skip: explained in prose above -->

where $u_i$ is the expected future utility of memory $i$ (how often it will be retrieved) and $r_i$ is the retrieval cost savings from consolidation (deduplication, better indexing).

| Symbol | Meaning |
|---|---|
| $u_i$ | Expected future retrieval frequency of memory $i$ |
| $r_i$ | Retrieval cost saved per access after consolidation |
| $C_{\text{consolidate}}$ | Compute cost of the consolidation pass |

**Mini-example:** 100 memories, average $u_i = 10$ expected retrievals, $r_i = 0.001$ token cost saved per retrieval. $V = 100 \times 10 \times 0.001 - 0.05 = \$0.95$ saved. The consolidation pass costs \$0.05 and saves \$0.95 — 19x ROI.

???+ eli5 "🧸 Explain Like I'm 5"
    Once a day, you organize your toy box. It costs you 5 minutes of work. But now you can find any toy in 10 seconds instead of 2 minutes. If you look for toys 10 times a day, you save 10 × (120 - 10) = 1100 seconds = 18 minutes. The 5 minutes of organizing saved you 18 minutes of searching. That's a good trade!

---

## Code Implementation

### Sleep-Time Processing Pipeline

```python
import time
import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Callable
from dataclasses import dataclass, field

@dataclass
class SleepTask:
    name: str
    priority: int  # 0 = highest
    cost_estimate: float  # estimated token cost
    interval: timedelta
    last_run: datetime = field(default_factory=datetime.now)
    handler: Callable = lambda: None

class SleepTimeProcessor:
    def __init__(self, model="gpt-4o-mini"):
        self.model = model
        self.tasks: List[SleepTask] = []
        self.logs: List[Dict] = []

    def add_memory_consolidation_task(self):
        async def consolidate():
            if not self.logs:
                return

            # Extract facts from recent logs
            combined = "\n".join(
                log["content"] for log in self.logs[-50:]
            )

            from openai import OpenAI
            client = OpenAI()

            resp = client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Extract unique, factual statements from this conversation "
                        f"history. Return as JSON list of strings. Skip duplicates.\n\n{combined}"
                    ),
                }],
            )

            # Clear processed logs
            self.logs = self.logs[:-50]

        self.tasks.append(SleepTask(
            name="memory_consolidation",
            priority=0,
            cost_estimate=0.01,
            interval=timedelta(hours=1),
            handler=consolidate,
        ))

    def add_reindex_task(self):
        async def reindex():
            pass  # Would rebuild vector index

        self.tasks.append(SleepTask(
            name="vector_reindex",
            priority=2,
            cost_estimate=0.10,
            interval=timedelta(days=1),
            handler=reindex,
        ))

    def log_interaction(self, content: str):
        self.logs.append({
            "timestamp": datetime.now(),
            "content": content,
        })

    async def process_sleep_cycle(self):
        """Run all due tasks in priority order until interrupted."""
        now = datetime.now()

        due_tasks = sorted(
            [t for t in self.tasks if now - t.last_run >= t.interval],
            key=lambda t: t.priority,
        )

        for task in due_tasks:
            try:
                await task.handler()
                task.last_run = now
            except Exception as e:
                print(f"Sleep task {task.name} failed: {e}")

    def is_idle(self, active_timeout: int = 300) -> bool:
        """Check if agent has been idle for `active_timeout` seconds."""
        if not self.logs:
            return True
        last_active = self.logs[-1]["timestamp"]
        return (datetime.now() - last_active).total_seconds() > active_timeout

# Usage
processor = SleepTimeProcessor()
processor.add_memory_consolidation_task()
processor.add_reindex_task()

async def agent_loop():
    while True:
        # Online mode: respond to user
        user_input = await get_user_input()
        response = generate_response(user_input)
        processor.log_interaction(user_input + response)

        # If idle, run sleep-time processing
        if processor.is_idle(timeout=60):
            await processor.process_sleep_cycle()

asyncio.run(agent_loop())
```

---

## Interview Angle

Interviewers ask about sleep-time compute to test whether you think about the full lifecycle of agent systems, not just the interactive path.

!!! info "What Interviewers Want to Hear"
    - **Idle time as resource**: Most agents are idle >80% of the time. Using that for consolidation is a free performance improvement.
    - **Consolidation before retrieval**: Better-organized memories mean faster, more relevant retrieval during online mode.
    - **Interrupt handling**: Sleep-time processing must be preemptible when a user returns. Checkpoints and progress tracking are essential.

**Common question phrasings:**

1. "Design a sleep-time processing system for a 24/7 customer support agent."
2. "How do you handle a user interrupting the agent's consolidation cycle?"
3. "Compare online memory updating vs. sleep-time batch consolidation. What are the trade-offs?"
4. "Your agent works well in the morning but degrades by evening as memories accumulate. How do you fix this?"
5. "Design a priority system for background tasks with limited compute budget."
6. "What information should be consolidated during sleep vs. updated in real-time?"
7. "How would you measure whether your sleep-time processing is actually improving agent performance?"
8. "Design a system where multiple agents consolidated shared experience during idle time."

## Common Mistakes

- **Non-preemptible processing**: Sleep-time consolidation takes 20 minutes and blocks when the user returns. Always make offline tasks interruptible with state checkpoints.
- **Consolidating too frequently**: Running full consolidation every 5 minutes wastes compute. Batch at reasonable intervals (hourly for ephemeral, daily for permanent).
- **Ignoring stale data**: Memories that were never consolidated get lost when logs are pruned. Set retention policies for raw logs vs. consolidated knowledge.
- **Overlapping online and offline writes**: Online writes to archival storage while offline consolidation is reading from it → race conditions. Use read/write locks or versioned writes.
- **No value tracking**: Running expensive consolidation that produces no useful output. Track consolidation value: how many deduplications, contradictions resolved, etc.

## Connections

- **Prerequisite:** [Virtual Context & Memory](virtual-context-memory.md) — Sleep-time compute is the consolidation engine for virtual memory systems.
- **Related:** [Memory Architectures](memory-architectures.md) — Understanding the four memory types is essential for knowing what to consolidate during sleep.
- **Related:** [Self-Improving Agents](self-improving-agents.md) — Sleep-time compute is a mechanism for self-improvement.
- **Related:** [Skill Libraries](skill-libraries.md) — Skills are refined and generalized during sleep-time practice sessions.
- **Next:** [Agent Benchmarks](agent-benchmarks.md) — Evaluate whether sleep-time compute actually improves benchmark performance.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary purpose of sleep-time compute in agent systems?", "options": ["To save money on LLM API costs", "To process background tasks like memory consolidation, deduplication, and re-indexing during idle periods", "To respond to user queries faster", "To shut down the agent overnight"], "correct": 1, "explanation": "Sleep-time compute processes work during idle periods — consolidating memories, updating knowledge bases, deduplicating archival storage, and re-indexing vector databases. This improves the agent without increasing response latency."}, {"question": "Why might an agent&#39;s performance degrade over a long conversation session without sleep-time consolidation?", "options": ["The agent gets tired from answering too many questions", "Memories accumulate in raw form, becoming noisy and redundant, making retrieval slower and less accurate", "The context window shrinks over time", "The API rate limit decreases"], "correct": 1, "explanation": "Without consolidation, every interaction is stored as a raw, noisy log entry. Duplicate facts, contradictions, and irrelevant details accumulate. Retrieval becomes less precise because similar facts compete for attention. Sleep-time consolidation distills this into clean, deduplicated, linked knowledge."}, {"question": "What is the most important design requirement for sleep-time processing?", "options": ["It must run on the fastest available hardware", "It must be preemptible and interruptible when the user returns", "It must process all data in one batch", "It must use a different LLM provider than online processing"], "correct": 1, "explanation": "Sleep-time processing must be preemptible — the user may return at any moment. If consolidation takes 20 minutes, the agent must be able to checkpoint and resume from where it left off. Blocking the agent for background tasks defeats the purpose of using idle time."}, {"question": "What is the analogy for sleep-time compute in biological systems?", "options": ["The fight-or-flight response", "Memory consolidation during sleep — replaying and strengthening important neural connections", "The digestive system processing food", "The immune system fighting infections"], "correct": 1, "explanation": "During sleep, biological brains replay the day&#39;s experiences, strengthen important memories (consolidation), link new information to existing knowledge (integration), and prune weak connections (forgetting). Agent sleep-time compute mirrors this exactly — consolidating episodic logs into structured knowledge."}, {"question": "What should happen to raw interaction logs after consolidation?", "options": ["They should be deleted immediately to save space", "They should be retained for a retention period and then pruned, since consolidated knowledge replaces them", "They should never be deleted — raw data is always valuable", "They should be archived to cold storage without deletion"], "correct": 1, "explanation": "After consolidation, the extracted knowledge is the valuable artifact. Raw logs contain the same information but in bulkier, noisier form. Keep raw logs for a retention period (for debugging and auditing) then prune them. The consolidated knowledge is more efficient for retrieval and less prone to noise."}]'></div>

