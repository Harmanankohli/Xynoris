---
title: "Skill Libraries"
tags:
  - agentic-systems
  - skill-libraries
  - self-improvement
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Skill Libraries

## TL;DR

Agents shouldn't relearn the same skill from scratch every time. Skill libraries let agents store, retrieve, and compose reusable behaviors — programmatically verified code snippets, prompt templates, tool-use patterns, and task decomposition strategies. Voyager (Wang et al., 2023) pioneered this for Minecraft agents: the agent discovers new skills through self-guided practice, verifies them via programmatic tests, and stores them in a growing library indexed by embedding. Each new task retrieves relevant skills and chains them into a program. This mirrors how software engineers build libraries of reusable functions. The hard problems are skill decomposition (what granularity makes a skill reusable?), verification (how do you know a skill is correct?), and composition (how do you chain skills without conflict?). The payoff is compounding improvement — the agent solves new tasks faster because it builds on everything it already learned.

**Interview key**: Design a skill acquisition and retrieval system, explain the Voyager loop, and discuss verification strategies.

???+ eli5 "🧸 Explain Like I'm 5"
    You learn to tie your shoes once. After that, you don't learn it again every time you put on shoes — you just remember "the shoe-tying move." A skill library is a box of these moves. When the agent encounters a new problem, it looks in the box to see if it has a move that will help. If not, it learns a new move and adds it to the box for next time.

---

## Intuition — The Toolbox Analogy

A carpenter has a toolbox. Each tool has a specific purpose: hammer for nails, saw for cutting, measuring tape for dimensions. When a new project arrives, the carpenter doesn't invent new tools — they combine existing ones. If they encounter a truly new problem (e.g., a new type of fastener), they buy or make a new tool and add it to the box.

Skill libraries work the same way. Each skill is a verified, reusable capability:

- **Task skill**: "How to search the web for recent news" — a sequence of search + extract + summarize
- **Code skill**: "How to paginate through an API" — a reusable code template with cursor/offset variants
- **Reasoning skill**: "How to decompose a multi-step problem" — a prompt template for chain-of-thought

```mermaid
flowchart TD
    subgraph SkillLibrary["Skill Library"]
        S1[Skill: Web Search]
        S2[Skill: API Pagination]
        S3[Skill: Data Validation]
        S4[Skill: Report Generation]
    end

    T[New Task] --> R[Retrieve Relevant Skills]
    R --> S1
    R --> S2
    R --> C[Compose Skills into Program]
    C --> E[Execute]
    E --> V{Verification}
    V -->|Pass| Done[Task Complete]
    V -->|Fail| L[Learn New Skill]
    L --> S5[New Skill]
    S5 --> SkillLibrary

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. The Voyager Loop

Voyager's skill acquisition loop (Wang et al., 2023) is the canonical implementation:

1. **Generate task**: Propose a curriculum task based on current capability gaps.
2. **Generate code**: Using retrieved skills, generate a program for the task.
3. **Execute & verify**: Run the program in the environment. Check success criteria.
4. **If success**: Create a new skill from the verified program. Store with embedding.
5. **If failure**: Use environmental feedback to refine the program (Reflexion-style).
6. **Update curriculum**: Remove mastered skills from curriculum; add harder tasks.

```text
Skill record:
  name: "collect_wood_with_axe"
  code: "/give @s diamond_axe\n/tp 100 64 200\n//for loop..."
  embedding: [0.23, -0.45, ...]
  prerequisites: ["craft_wooden_axe", "find_trees"]
  verification: "agent has wood in inventory"
  usage_count: 47
```

### 2. Skill Representation

Each skill in the library contains:

| Field | Description | Example |
|---|---|---|
| **name** | Human-readable identifier | `api_pagination_offset` |
| **code** | Executable program or prompt | Python function + LLM prompt |
| **embedding** | Semantic vector for retrieval | `[0.12, -0.34, ...]` |
| **prerequisites** | Skills that must be available first | `['api_auth', 'json_parsing']` |
| **verification** | Programmatic check | `assert len(results) == total_items` |
| **parameters** | Input/output schema | `{"api_url": "string", "page_size": "int"}` |
| **usage_count** | How often retrieved | 142 |
| **success_rate** | Fraction of successful uses | 0.93 |

### 3. Skill Retrieval and Composition

When a new task arrives:

1. **Encode** the task as an embedding.
2. **Retrieve** top-k skills by cosine similarity.
3. **Score and filter** skills by prerequisite satisfaction and success rate.
4. **Compose** skills into a program. The composition can be:
   - Sequential: skill A → skill B → skill C
   - Parallel: skills A and B run independently, C combines results
   - Conditional: if condition then skill A else skill B

```python
def compose_program(task, retrieved_skills):
    program = []
    for skill in retrieved_skills:
        if not all(skill.name in retrieved_skills for prereq in skill.prerequisites):
            continue  # Skip if prerequisites not met
        program.append(skill.code)
    return "\n".join(program)
```

### 4. Growth Dynamics

A skill library compounds over time. The value is in the connections — skills that can be combined produce geometric growth in task coverage. The library must be curated: low-quality skills drag down retrieval precision. Filter by:

- **Minimum success rate threshold** (e.g., > 0.7)
- **Minimum usage count** (e.g., > 5 uses before keeping)
- **Age-out stale skills** that haven't been used in 30 days

---

## Key Equations

### Skill Library Coverage

The total number of tasks $T$ the agent can solve given a skill library $S$:

$$T(S) = \sum_{k=1}^{|S|} \binom{|S|}{k} \cdot p_{\text{compose}}^k$$

<!-- eli5-skip: explained in prose above -->

Read this as: the agent can combine any subset of $k$ skills, and each combination succeeds with probability $p_{\text{compose}}^k$ (assuming independent skill success).

| Symbol | Meaning |
|---|---|
| $|S|$ | Number of skills in library |
| $p_{\text{compose}}$ | Probability a composition of two skills succeeds |
| $k$ | Number of skills composed together |

**Mini-example:** 20 skills, $p_{\text{compose}} = 0.9$. Total solvable tasks ≈ sum of all 20-choose-k combinations = millions. But with $p_{\text{compose}} = 0.5$ (skills are poorly designed), coverage drops to a few dozen. Quality of individual skills drives composition success.

???+ eli5 "🧸 Explain Like I'm 5"
    If you have 20 LEGO bricks and every brick clicks together easily, you can build millions of things by combining them. But if the bricks don't fit well together, you can only build a few things. Skill libraries are like LEGO bricks — the better each skill is designed, the more things you can build by combining them.

### Skill Retrieval Relevance

The retrieval score for skill $s$ given task $t$:

$$R(s, t) = \text{sim}(\text{emb}(s), \text{emb}(t)) \cdot \text{success rate}(s) \cdot \text{novelty bonus}(s)$$

<!-- eli5-skip: explained in prose above -->

Read this as: retrieve skills that are relevant, reliable, and add information not already present.

| Symbol | Meaning |
|---|---|
| $\text{sim}$ | Cosine similarity of embeddings |
| $\text{success rate}(s)$ | Historical success fraction |
| $\text{novelty bonus}(s)$ | Penalty for skills already retrieved in same session |

**Mini-example:** Skill A: sim=0.9, success=0.95, novelty=1.0 → score 0.855. Skill B: sim=0.85, success=0.6, novelty=1.5 → score 0.765. Skill A wins despite lower novelty because its success rate dominates.

???+ eli5 "🧸 Explain Like I'm 5"
    You're looking for a tool in your toolbox to fix a squeaky door. You have a "hammer" that matches 90% — useful for many things. You also have a "door oil" that only matches 85% but is a more specific tool. You also consider: have I already used the hammer on this door? Maybe I should try the door oil first since I haven't tried it yet.

---

## Code Implementation

### Skill Library with Embedding Retrieval

```python
import json
import numpy as np
from openai import OpenAI
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field

client = OpenAI()

@dataclass
class Skill:
    name: str
    code: str  # Python code or LLM prompt
    description: str
    prerequisites: List[str] = field(default_factory=list)
    parameters: Dict = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    usage_count: int = 0
    success_count: int = 0

    @property
    def success_rate(self) -> float:
        if self.usage_count == 0:
            return 0.5
        return self.success_count / self.usage_count

class SkillLibrary:
    def __init__(self):
        self.skills: Dict[str, Skill] = {}

    def add_skill(self, skill: Skill):
        resp = client.embeddings.create(
            model="text-embedding-3-small",
            input=f"{skill.name}: {skill.description}",
        )
        skill.embedding = resp.data[0].embedding
        self.skills[skill.name] = skill

    def retrieve(self, task: str, k: int = 5) -> List[Skill]:
        resp = client.embeddings.create(
            model="text-embedding-3-small",
            input=task,
        )
        task_emb = resp.data[0].embedding

        scored = []
        for skill in self.skills.values():
            if skill.embedding is None:
                continue
            sim = np.dot(task_emb, skill.embedding) / (
                np.linalg.norm(task_emb) * np.linalg.norm(skill.embedding)
            )
            score = sim * skill.success_rate
            scored.append((score, skill))

        scored.sort(reverse=True)

        # Check prerequisites
        result = []
        for _, skill in scored[:k]:
            if all(p in self.skills for p in skill.prerequisites):
                result.append(skill)

        return result[:k]

    def verify_and_store(self, task: str, code: str, verify_fn: Callable) -> Optional[Skill]:
        """Verify a new skill and store it if it passes."""
        try:
            success = verify_fn(code)
        except Exception:
            return None

        name = task.lower().replace(" ", "_")[:50]
        skill = Skill(
            name=name,
            code=code,
            description=task,
            usage_count=0,
            success_count=1 if success else 0,
        )

        if success:
            self.add_skill(skill)
            return skill
        return None

    def compose(self, task: str) -> str:
        skills = self.retrieve(task, k=3)
        if not skills:
            return ""

        program = []
        for skill in skills:
            skill.usage_count += 1
            program.append(f"# Skill: {skill.name}")
            program.append(skill.code)

        return "\n\n".join(program)

# Voyager-style skill acquisition
def create_initial_skills():
    lib = SkillLibrary()

    search_skill = Skill(
        name="web_search",
        code="""import requests
def web_search(query, num_results=5):
    response = requests.get(
        f"https://api.duckduckgo.com/?q={query}&format=json"
    )
    return response.json()""",
        description="Search the web for information using DuckDuckGo API",
        parameters={"query": "string", "num_results": "int"},
    )
    lib.add_skill(search_skill)

    paginate_skill = Skill(
        name="api_paginate",
        code="""def paginate(api_fn, max_pages=10):
    results = []
    cursor = None
    for _ in range(max_pages):
        page = api_fn(cursor=cursor)
        results.extend(page['items'])
        cursor = page.get('next_cursor')
        if not cursor:
            break
    return results""",
        description="Paginate through an API with cursor-based pagination",
        prerequisites=["web_search"],
        parameters={"api_fn": "function", "max_pages": "int"},
    )
    lib.add_skill(paginate_skill)

    return lib

library = create_initial_skills()
retrieved = library.retrieve("I need to search for recent papers on transformers")
for skill in retrieved:
    print(f"{skill.name} (success rate: {skill.success_rate:.2f})")
```

---

## Interview Angle

Interviewers probe skill libraries to see if you understand the acquisition-retrieval-composition lifecycle and how agents compound their capabilities.

!!! info "What Interviewers Want to Hear"
    - **Acquisition loop**: How does the agent discover what skills it needs? Voyager-style curriculum learning.
    - **Verification is essential**: Unverified skills are liabilities. Every skill needs a programmatic test.
    - **Granularity trade-off**: Too coarse = inflexible. Too fine = combinatorially complex retrieval.

**Common question phrasings:**

1. "Design a system where an agent builds a library of reusable code patterns over time."
2. "How does Voyager's skill acquisition loop work? Walk me through the curriculum generation."
3. "Your agent keeps retrieving irrelevant skills. Diagnose the problem and fix it."
4. "How do you prevent skill library bloat — low-quality or duplicate skills degrading retrieval?"
5. "Design a skill composition system that can chain 5+ skills without conflicts."
6. "Compare Voyager-style skill libraries with Reflexion-style reflection memory."
7. "How do you handle skill versioning — a skill that was correct 6 months ago but is now obsolete?"
8. "Design a skill that is itself a skill composition strategy (meta-skill)."

## Common Mistakes

- **No verification**: Storing skills without programmatic tests means the library fills with incorrect code. Every skill needs an `assert` or test case.
- **Too coarse granularity**: A "build_entire_application" skill is never reusable. Break skills into single-responsibility units: "parse_json," "validate_email," "send_api_request."
- **Ignoring prerequisites**: Retrieving a skill that depends on other unavailable skills causes composition failures. Track and check prerequisites.
- **No deduplication**: The same skill pattern gets stored 20 times with minor variations. Deduplicate by semantic similarity and parameter schema.
- **No usage tracking**: Without usage counts and success rates, retrieval cannot prioritize reliable skills. Track every retrieval and outcome.
- **Static library**: Skills never get updated as the environment changes. Implement versioning and automatic retesting.

## Connections

- **Prerequisite:** [Reflection Patterns](reflection-patterns.md) — Reflexion is used during skill acquisition to refine failed attempts.
- **Related:** [Verbal RL & Reflexion](verbal-rl-reflexion.md) — Skill libraries store procedural knowledge acquired through verbal RL loops.
- **Related:** [Self-Improving Agents](self-improving-agents.md) — Skill libraries are a mechanism for compounding self-improvement.
- **Related:** [Sleep-Time Compute](sleep-time-compute.md) — Skill practice and refinement happen during idle periods.
- **Paper:** [Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291) — Wang et al., 2023.
- **Next:** [Agent Framework Comparison](agent-framework-comparison.md) — How different frameworks support skill libraries.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core idea behind skill libraries for agents?", "options": ["Agents should download skills from the internet", "Agents store, retrieve, and compose reusable verified behaviors rather than learning them from scratch each time", "Skills are hardcoded by developers", "Skill libraries replace the need for an LLM"], "correct": 1, "explanation": "Skill libraries let agents accumulate verified, reusable capabilities. Each skill is a programmatically tested behavior that can be retrieved by semantic similarity and composed with other skills. This compounds the agent&#39;s capabilities over time — new tasks get solved faster because they build on existing skills."}, {"question": "What is the Voyager skill acquisition loop?", "options": ["Generate task → try random actions → store anything that works", "Generate curriculum task → retrieve skills → generate code → execute → verify → store new skill if successful → update curriculum", "Download all skills from a public repository", "Ask a human to define every skill"], "correct": 1, "explanation": "Voyager proposes tasks based on current capability gaps, retrieves existing skills, generates code, executes it in the environment, verifies success programmatically, stores the verified program as a new skill, and updates the curriculum to propose harder tasks. This creates a virtuous cycle of skill accumulation."}, {"question": "Why is verification critical for skill libraries?", "options": ["Verification is optional — skills will be filtered by usage", "Unverified skills may be incorrect or harmful. A programmatic test (assertion, test case) must pass before a skill is stored", "Verification only matters for safety-critical skills", "The LLM&#39;s own confidence score is sufficient verification"], "correct": 1, "explanation": "Without verification, the library fills with incorrect or partially correct skills. Retrieving and composing unverified skills compounds errors. Every skill must have a programmatic verification — a test that passes before storage and can be re-run periodically to detect regressions."}, {"question": "What is the granularity trade-off in skill design?", "options": ["Coarse skills are always better because they do more work", "Fine-grained skills are always better because they&#39;re more flexible", "Too coarse = less reusable; too fine = too many skills to retrieve and compose effectively", "Granularity doesn&#39;t matter — embedding retrieval handles it"], "correct": 2, "explanation": "Too coarse (&#39;build the whole app&#39;) means the skill is rarely reusable — every new task needs a different coarse skill. Too fine (&#39;increment variable i&#39;) means the library has thousands of tiny skills, making retrieval noisy and composition complex. The sweet spot is single-responsibility skills: a skill should do one thing well and compose cleanly."}, {"question": "How should a skill library handle skill versioning and obsolescence?", "options": ["Never update skills — frozen libraries are stable", "Periodically retest skills, deprecate failures, and update or remove stale skills based on recency and success rate", "Delete all skills older than 30 days", "Skills are automatically updated by the LLM whenever they&#39;re retrieved"], "correct": 1, "explanation": "Skills can become obsolete as APIs change, libraries update, or the environment evolves. Periodically retest all skills against their verification criteria. Deprecate failing skills (don&#39;t delete — the code may still be useful for debugging) and apply recency weighting in retrieval scoring so fresh skills are preferred over stale ones."}]'></div>

