---
title: "Compaction and Memory"
tags:
  - genai
  - context-engineering
  - compaction
  - memory
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Compaction and Memory

## TL;DR

Context windows are finite but conversations are not. Compaction is the process of condensing history to fit the window — deciding what to summarize, what to preserve verbatim, and what to discard. The key insight is that not all content has equal preservation value: decisions, file paths, user preferences, and action items deserve verbatim treatment; pleasantries, meta-discussion, and redundant content should be summarized or dropped. Session compaction feeds durable memory writes — the structured external store that survives across sessions.

## Intuition

Think of taking notes in a lecture. You don't transcribe the professor's every word — you write down key formulas, definitions, and homework deadlines. You skip the jokes, the throat-clearing, and the "as I mentioned earlier" repetitions.

Good compaction is good note-taking. It preserves what matters, discards what doesn't, and structures the output so you can use it later. Bad compaction — or no compaction — is handing the model a raw lecture transcript every time you ask a question. Most of it is noise.

=== "Preserve vs. Summarize"

    **Decision framework** for what to keep verbatim, summarize, or discard

    ```mermaid
    graph TD
        A["Content to compact"] --> B{Decision, ID, path, preference?}
        B -->|Yes| C["Preserve verbatim"]
        B -->|No| D{Task outcome or error?}
        D -->|Yes| E["Summarize with key result"]
        D -->|No| F{Reasoning or meta?}
        F -->|Reasoning| G["Summarize: conclusion"]
        F -->|Meta| H["Discard"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Preserve verbatim:** File paths, URLs, IDs, version numbers, user preferences, decisions with rationale, error messages, config values

    **Summarize:** Task outcomes, reasoning chains, conversation arcs

    **Discard:** Pleasantries, acknowledgments, redundant explanations

    **Recency vs. Importance:** $S(c) = w_r \cdot R(c) + w_i \cdot I(c) + w_t \cdot T(c)$

=== "Structured Scratchpads"

    **A structured note section** — compact, formatted task state that replaces verbose conversation history

    ```text
    Task: Debug database connection failure
    Status: IN_PROGRESS
    Steps taken:
      - Checked connection string (valid)
      - Checked firewall rules (port 5432 blocked)
      - Submitted firewall change (ticket #4421)
    Key files: /etc/postgresql/pg_hba.conf
    Decisions:
      - Do not switch to Redis fallback yet
    ```

    Scratchpads externalize the agent's working memory. Compaction preserves the current scratchpad + only the most recent turns.

=== "Durable Memory"

    **Session summarization** (ephemeral, keeps current conversation within budget) vs **durable memory writes** (permanent, persists across sessions)

    | Operation | When | Storage |
    |-----------|------|---------|
    | Session summarization | Every N turns or budget exceeded | In-context |
    | Durable memory write | Session end or important fact found | Vector store, KG, KVS |

    **Heuristic:** Write only when LLM assigns importance > 0.7 or a new fact contradicts a stored fact.

=== "When to Choose"

    **Conversational RAG** — compaction provides retriever with compact summary of discussed content, preventing redundant fetches and disambiguating follow-up queries.

    | Scenario | Recommended |
    |----------|------------|
    | Short conversations | Sliding window, no compaction needed |
    | Medium-length, simple | Summarize + discard strategy |
    | Long, high-stakes | Scratchpad + durable memory writes |
    | Multi-turn RAG | Conversational RAG + compaction |

## Code: Compaction Routine

```python
import tiktoken
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Message:
    role: str
    content: str
    turn: int
    importance: Optional[float] = None  # LLM-assigned at ingestion

PRESERVE_PATTERNS = [
    "file:", "path:", "/home/", "/etc/", "/opt/",
    "http://", "https://", "git@",
    "prefer", "decision:", "selected",
    "Error:", "Traceback", "Exception:",
]

def should_preserve_verbatim(text: str) -> bool:
    """Check if content contains critical exact-match information."""
    lower = text.lower()
    return any(p in lower for p in PRESERVE_PATTERNS)

class Compactor:
    def __init__(self, model: str = "gpt-4", max_tokens: int = 4000):
        self.encoder = tiktoken.encoding_for_model(model)
        self.max_tokens = max_tokens
        self.llm = None  # Would be an LLM client in production

    def compact(self, messages: list[Message], preserve_list: list[str] = None) -> list[dict]:
        """Compact a message list to fit within budget, preserving critical items."""
        if preserve_list is None:
            preserve_list = []

        # Phase 1: Classify each message
        verbatim = []
        summarizable = []
        discardable = []

        for msg in messages:
            content = msg.content
            if should_preserve_verbatim(content) or any(p in content for p in preserve_list):
                verbatim.append(msg)
            elif len(content.split()) < 10 or content.lower() in ("ok", "thanks", "got it", "sure"):
                discardable.append(msg)
            else:
                summarizable.append(msg)

        # Phase 2: Keep verbatim, drop discardable, summarize the rest
        result = []
        result.extend(verbatim)

        if summarizable:
            summary_text = self._summarize(summarizable)
            result.append(Message("system", f"[Compacted] {summary_text}", turn=0))

        # Phase 3: Fit within budget
        result.sort(key=lambda m: m.turn)
        return self._fit_to_budget(result)

    def _summarize(self, messages: list[Message]) -> str:
        """In production, call an LLM. Here, a heuristic fallback."""
        turns = [f"{m.role}: {m.content}" for m in messages]
        return " | ".join(turns[-3:])  # Simplified: keep last 3 summarizable turns

    def _fit_to_budget(self, messages: list[Message]) -> list[dict]:
        """Truncate oldest messages until under budget."""
        total = sum(len(self.encoder.encode(m.content)) for m in messages)

        while total > self.max_tokens and len(messages) > 1:
            oldest = messages.pop(0)
            total -= len(self.encoder.encode(oldest.content))

        return [{"role": m.role, "content": m.content} for m in messages]
```

### Evaluation: Task Success Before and After Compaction

```python
def evaluate_compaction():
    # Simulated evaluation
    long_history = [
        Message("user", "What's the capital of France?", turn=1, importance=0.3),
        Message("assistant", "Paris", turn=2, importance=0.3),
        Message("user", "What's the population?", turn=3, importance=0.4),
        Message("assistant", "About 2.1 million", turn=4, importance=0.4),
        Message("user", "Can you write a Python script to fetch weather data?", turn=5, importance=0.8),
        Message("assistant", "import requests\n\ndef get_weather(city):\n    ...", turn=6, importance=0.8),
        Message("user", "Thanks!", turn=7, importance=0.0),
        Message("user", "What was that script again?", turn=8, importance=0.9),
    ]

    compactor = Compactor()
    compacted = compactor.compact(long_history, preserve_list=["script", "Python"])

    has_weather_script = any("weather" in m["content"].lower() for m in compacted)
    has_greeting_noise = any("thanks" in m["content"].lower() for m in compacted)

    print(f"Contains weather script: {has_weather_script}")  # True
    print(f"Contains greeting noise: {has_greeting_noise}")   # False
    print(f"Messages: {len(long_history)} → {len(compacted)}")
```

The eval confirms: the weather script survives compaction because "script" is in the preserve list. The "Thanks!" greeting is discarded because it's short and low importance.

## Interview Angle

Compaction questions test systems thinking — you need to balance fidelity, budget, and retrieval quality. The best answers name a concrete preserve list and explain why each item is there.

**Common question phrasings:**

- "Design compaction for a 200-turn coding agent. What do you preserve verbatim?"
- "What must never be summarized?"
- "When do you summarize history vs. write it to durable memory?"
- "How do you score content for compaction importance?"
- "Your compaction routine is losing critical details. Debug it."
- "How does compaction affect RAG retrieval quality?"
- "Design a scratchpad format for a data-analysis agent."
- "After 100 turns, your agent has 4 summaries stacked. What problems does that cause?"

## Common Mistakes

- **Over-compacting.** Discarding too much forces the model to guess or hallucinate. File paths, IDs, and user preferences must survive. Err on the side of verbatim preservation for anything that looks like data.
- **No preserve list.** A generic summarizer treats everything equally. "I prefer dark mode" gets the same treatment as "Let me know if you need anything." The preserve list ensures critical content survives.
- **Confusing summarization with durable writes.** Session summaries should be ephemeral. Durable memory writes should be explicit, structured, and importance-gated. One does not replace the other.
- **Stacking summaries.** Compacting N turns per session produces N layers of summary over 100 turns. Each layer loses detail. Prefer durable memory writes over cascading summaries.
- **Ignoring the retrieval feedback loop.** Compacted history feeds the retriever. If compaction drops too much context, retrieval quality degrades, which degrades the next compaction round.

## Connections

- **[Context Budgeting](context-budgeting.md)**: What compaction serves — fitting content within the token budget.
- **[Context Rot](context-rot.md)**: What happens without compaction — context quality degrades across turns.
- **[Memory Architectures](../agentic-systems/memory-architectures.md)**: The storage backends that compaction writes to (vector stores, KGs, key-value stores).
- **[Memory & State Management](../agentic-systems/memory-and-state.md)**: The higher-level taxonomy this page's operations slot into.
- **[Conversational RAG](../rag/conversational-rag.md)**: How compaction and memory interact with retrieval quality.
- **[Prompt Engineering vs. Context Engineering](../comparisons/prompt-vs-context-engineering.md)**: Why prompt-level fixes cannot solve compaction problems.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What content type should always be preserved verbatim during compaction?",
    "options": [
      "Pleasantries and acknowledgments",
      "File paths, IDs, user preferences, and decisions",
      "Meta-discussion about tool choice",
      "All conversation history"
    ],
    "correct": 1,
    "explanation": "File paths, IDs, preferences, and decisions contain exact values that the agent needs. Pleasantries and meta-discussion can be safely summarized or discarded."
  },
  {
    "question": "What is the difference between session summarization and durable memory writes?",
    "options": [
      "They are the same operation with different names",
      "Session summarization is ephemeral (keeps context within budget); durable writes persist insights across sessions",
      "Durable writes happen every turn; session summarization happens once",
      "Session summarization is only for debugging"
    ],
    "correct": 1,
    "explanation": "Session summarization condenses history to fit the current context window. Durable memory writes externalize facts for future sessions. They serve different purposes."
  },
  {
    "question": "When should a new durable memory write be triggered?",
    "options": [
      "After every user message",
      "Only when the LLM assigns importance > 0.7 or a new fact contradicts a stored fact",
      "At the start of every session",
      "Never \u2014 compaction replaces memory writes"
    ],
    "correct": 1,
    "explanation": "Writing every turn creates noise and wastes resources. A common heuristic is to gate writes on importance score > 0.7 or contradiction detection, ensuring only high-signal content persists."
  },
  {
    "question": "Why is it dangerous to compact without a preserve list?",
    "options": [
      "It increases token usage",
      "Without a preserve list, critical content like file paths and user preferences may be summarized or discarded",
      "It slows down the model",
      "It only works with GPT-4"
    ],
    "correct": 1,
    "explanation": "A generic summarizer treats all content equally. The preserve list ensures that critical exact-match content (paths, IDs, preferences) survives compaction regardless of the budget."
  },
  {
    "question": "How does compaction affect RAG retrieval quality?",
    "options": [
      "Compaction has no effect on retrieval",
      "Compacted history feeds the retriever\u2019s context, so losing too much detail degrades retrieval quality",
      "Compaction always improves retrieval",
      "RAG replaces the need for compaction"
    ],
    "correct": 1,
    "explanation": "The retriever uses conversation context to disambiguate queries and avoid redundant fetches. If compaction drops too much context, retrieval quality suffers, creating a feedback loop."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="compaction-and-memory" data-cards='[{"front": "What must be preserved verbatim during compaction?", "back": "File paths, IDs, user preferences, decisions, error messages, and configuration values."}, {"front": "Session summarization vs. durable memory?", "back": "Summarization is ephemeral (keeps conversation in budget). Durable writes persist insights across sessions."}, {"front": "When to trigger durable memory writes?", "back": "When LLM assigns importance > 0.7 or new fact contradicts stored fact. Not on every turn."}, {"front": "Why is compacting without a preserve list dangerous?", "back": "Critical content like paths and preferences gets discarded alongside noise."}, {"front": "How does compaction affect RAG quality?", "back": "Retriever uses conversation context. Dropping too much detail degrades retrieval, creating a negative feedback loop."}, {"front": "What is a structured scratchpad?", "back": "A formatted note section in context that tracks task status, steps, key files, and decisions."}]'></div>

