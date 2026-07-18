---
title: "Swarm Architectures"
tags:
  - agentic-systems
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Swarm Architectures

## TL;DR

Swarm architectures coordinate many simple agents without a central controller — intelligence emerges from local interactions and simple rules. Inspired by biological swarms (ants, bees, birds), these systems use **Particle Swarm Optimization (PSO)** for continuous optimization, **Ant Colony Optimization (ACO)** for pathfinding and routing, and **parallel swarms** for LLM-based agents that explore solution spaces collectively. The key insight: you don't need a smart leader — you need many simple agents following the right local rules. Emergent behavior — where the swarm does things no individual agent planned — is both the power and the risk. Swarms excel at exploration, diversity, and robustness but struggle with tasks requiring coordinated sequential reasoning.

**Interview key**: Design a swarm of code-generation agents that explore different implementations of a feature — how do they share findings, avoid redundant work, and converge on the best solution?

???+ eli5 "🧸 Explain Like I'm 5"
    Think about ants finding food. No ant is in charge. Each ant just wanders around, leaves a scent trail when it finds food, and other ants follow the strongest trails. Over time, the whole colony finds the shortest path to the food. Swarm architectures work the same way — lots of simple agents, each following simple rules, figure out complex things together without anyone giving orders. It's like a flash mob: no conductor, but everyone ends up in the right place.

---

## Intuition — The Ant Colony Analogy

An ant colony finds the shortest path to food through stigmergy — indirect coordination via the environment. Each ant:
1. Wanders randomly
2. When it finds food, returns to the nest leaving a pheromone trail
3. Follows trails with stronger pheromone concentrations
4. Pheromones evaporate over time (weaker trails disappear)

The result: the shortest path gets the most pheromone reinforcement because ants complete the round trip faster. The colony collectively optimizes without any individual ant having a map.

```mermaid
flowchart LR
    subgraph "Ant Colony Path Optimization"
        N[Nest] -->|"Path A (long)"| F[Food]
        N -->|"Path B (short)"| F
    end

    subgraph "Individual Ant Rules"
        R1["1. Wander randomly"]
        R2["2. Follow strong pheromone trails"]
        R3["3. Deposit pheromone when returning with food"]
        R4["4. Pheromone evaporates over time"]
    end

    subgraph "Emergent Result"
        E1["Shortest path reinforced most"]
        E2["Colony converges on optimal route"]
        E3["Adapts to obstacles (new paths form)"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

Swarm architectures for LLM agents apply the same principle: agents explore solution spaces in parallel, share findings through a common signal (votes, scores, shared memory), and converge on the best solutions through reinforcement of successful patterns.

---

## How It Works

### 1. Particle Swarm Optimization (PSO) for Agents

PSO optimizes a solution by moving a population of candidate solutions (particles) through the search space. Each particle adjusts its position based on its own best-known position and the swarm's best-known position.

```mermaid
flowchart TD
    subgraph "PSO Agent Optimization"
        INIT["Initialize agent population<br/>with random configurations"]
        EVAL["Evaluate each agent<br/>on task performance"]
        UPDATE["Update personal best<br/>& global best positions"]
        MOVE["Move agents toward<br/>personal + global best"]
        CONV["Check convergence"]
    end

    INIT --> EVAL
    EVAL --> UPDATE
    UPDATE --> MOVE
    MOVE --> CONV
    CONV -->|"not converged"| EVAL
    CONV -->|"converged"| BEST["Return global best solution"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**PSO for LLM agent configuration**:
- **Position**: Encodes agent parameters (temperature, top-p, system prompt embedding, tool set)
- **Velocity**: How much the configuration changes between iterations
- **Personal best**: Best-performing configuration for each particle
- **Global best**: Best configuration across all particles

### 2. Ant Colony Optimization (ACO) for Agent Task Routing

ACO uses pheromone trails to find optimal paths through a graph. In agent systems, the graph is the task decomposition — agents lay "pheromone" on successful decompositions and subtask sequences.

```python
import random
import math
from dataclasses import dataclass, field

@dataclass
class ACOConfig:
    num_agents: int = 20
    evaporation_rate: float = 0.1
    alpha: float = 1.0  # pheromone influence
    beta: float = 2.0   # heuristic influence
    num_iterations: int = 100

class AntColonyOptimizer:
    def __init__(self, config: ACOConfig, graph: dict):
        self.config = config
        self.graph = graph  # adjacency dict: {node: {neighbor: cost}}
        self.pheromones = {u: {v: 1.0 for v in neighbors} for u, neighbors in graph.items()}

    def _heuristic(self, u: str, v: str) -> float:
        return 1.0 / self.graph[u][v] if self.graph[u][v] > 0 else 1e6

    def _select_next(self, current: str, visited: set) -> str:
        candidates = [n for n in self.graph[current] if n not in visited]
        if not candidates:
            return None

        weights = []
        for n in candidates:
            tau = self.pheromones[current][n] ** self.config.alpha
            eta = self._heuristic(current, n) ** self.config.beta
            weights.append(tau * eta)

        total = sum(weights)
        probs = [w / total for w in weights]
        return random.choices(candidates, weights=probs, k=1)[0]

    def optimize(self, start: str, end: str) -> tuple[list[str], float]:
        best_path = None
        best_cost = float('inf')

        for iteration in range(self.config.num_iterations):
            paths = []
            for _ in range(self.config.num_agents):
                path = [start]
                current = start
                visited = {start}
                while current != end:
                    next_node = self._select_next(current, visited)
                    if next_node is None:
                        break
                    path.append(next_node)
                    visited.add(next_node)
                    current = next_node
                if path[-1] == end:
                    cost = sum(self.graph[path[i]][path[i+1]] for i in range(len(path)-1))
                    paths.append((path, cost))
                    if cost < best_cost:
                        best_cost = cost
                        best_path = path

            # Evaporate
            for u in self.pheromones:
                for v in self.pheromones[u]:
                    self.pheromones[u][v] *= (1 - self.config.evaporation_rate)

            # Deposit
            for path, cost in paths:
                deposit = 1.0 / cost
                for i in range(len(path) - 1):
                    self.pheromones[path[i]][path[i+1]] += deposit

        return best_path, best_cost
```

### 3. Parallel Swarms for LLM Agents

Multiple LLM agents independently explore solutions to the same problem. They share results through a common arena (vote or score aggregation). The swarm converges on the most promising approaches.

```mermaid
flowchart TB
    subgraph "LLM Swarm Architecture"
        Q[Problem] --> S[Swarm Coordinator]

        S --> A1["Agent A<br/>Temperature: 0.8"]
        S --> A2["Agent B<br/>Temperature: 0.2"]
        S --> A3["Agent C<br/>Temperature: 1.0"]
        S --> A4["Agent D<br/>Different prompt"]

        A1 --> ARENA[Common Arena]
        A2 --> ARENA
        A3 --> ARENA
        A4 --> ARENA

        ARENA --> EVAL{Evaluation}
        EVAL -->|"Top solutions"| REFINE["Refinement Phase"]
        EVAL -->|"Discard"| DISCARD["Discard"]

        REFINE --> ROUND2["Next swarm round<br/>(informed by top solutions)"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key design decisions**:

| Decision | Options | Trade-off |
|---|---|---|
| **Swarm size** | 3-20 agents | Larger swarm = more diverse solutions but higher cost |
| **Diversity mechanism** | Temperature, prompt, model, tool set | More diversity = better exploration, worse convergence |
| **Arena protocol** | Vote, score, rank, or free text | Structured = faster convergence, less creative |
| **Convergence criteria** | Score threshold, diversity threshold, budget | Tight = premature convergence, loose = wasted cost |
| **Refinement strategy** | Best-only, top-k, weighted ensemble | Best-only converges fast, ensemble is more robust |

### 4. Emergent Behavior in Agent Swarms

Emergent behavior occurs when the swarm exhibits capabilities that no individual agent possesses. Examples:

| Domain | Individual Rule | Emergent Behavior |
|---|---|---|
| **Customer support** | Each agent handles its queue | Automatic load balancing without a dispatcher |
| **Content moderation** | Each agent flags violations | Collective consensus on borderline cases |
| **Code generation** | Each agent writes one function | Coordinated feature implementation |
| **Research** | Each agent follows citations | Discovery of research clusters and trends |

**The emergence spectrum**:

```mermaid
graph LR
    subgraph "Emergence Spectrum"
        COORD["Coordinated<br/>(planned)"]
        EMERG["Emergent<br/>(unplanned)"]
        CHAOS["Chaotic<br/>(unproductive)"]
    end

    COORD -->|"+ local autonomy"| EMERG
    EMERG -->|"+ too much autonomy"| CHAOS

    style COORD fill:#4CAF50
    style EMERG fill:#FFC107
    style CHAOS fill:#F44336

linkStyle default stroke:#888,stroke-width:1.5px;
```

The art of swarm design is tuning the autonomy level so the system operates in the emergent regime — productive unplanned coordination — without tipping into chaos.

---

## Code Implementation

### Parallel LLM Swarm

```python
import asyncio
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class SwarmConfig:
    num_agents: int = 8
    temperatures: list[float] = field(default_factory=lambda: [0.2, 0.5, 0.8, 1.0, 0.3, 0.7, 0.9, 1.2])
    max_rounds: int = 3
    top_k: int = 3

class LLMSwarm:
    def __init__(self, config: SwarmConfig, llm: Callable):
        self.config = config
        self.llm = llm

    async def agent_worker(self, agent_id: int, problem: str, round_num: int, context: str = "") -> dict:
        temperature = self.config.temperatures[agent_id % len(self.config.temperatures)]
        prompt = f"""Round {round_num + 1}. Solve this problem:
{problem}

{'Previous best solutions:' + context if context else ''}
Generate your solution. Be creative — you have a different perspective from other agents."""
        response = self.llm(prompt, temperature=temperature)
        score = await self._evaluate_solution(response)
        return {"agent_id": agent_id, "solution": response, "score": score}

    async def _evaluate_solution(self, solution: str) -> float:
        eval_prompt = f"Rate this solution from 0 to 1: {solution[:500]}"
        rating = self.llm(eval_prompt, temperature=0.0)
        try:
            return float(rating.strip())
        except ValueError:
            return 0.5

    async def run(self, problem: str) -> list[dict]:
        all_solutions = []
        for round_num in range(self.config.max_rounds):
            context = ""
            if all_solutions:
                top = sorted(all_solutions, key=lambda x: x["score"], reverse=True)[:self.config.top_k]
                context = "\n".join(f"Solution {s['agent_id']} (score {s['score']:.2f}): {s['solution'][:200]}" for s in top)

            tasks = [
                self.agent_worker(i, problem, round_num, context)
                for i in range(self.config.num_agents)
            ]
            round_solutions = await asyncio.gather(*tasks)
            all_solutions.extend(round_solutions)

        ranked = sorted(all_solutions, key=lambda x: x["score"], reverse=True)
        return ranked[:5]

async def main():
    swarm = LLMSwarm(SwarmConfig(), lambda p, t=0.7: f"Mock solution for: {p[:50]} (temp={t})")
    results = await swarm.run("Design a rate-limiting algorithm for a distributed API gateway")
    for r in results:
        print(f"Agent {r['agent_id']}: score={r['score']:.2f}")

asyncio.run(main())
```

### Voter Swarm for Consensus

```python
from collections import Counter
from dataclasses import dataclass

@dataclass
class VoterSwarm:
    num_voters: int = 7
    llm: callable = None

    def vote_on_options(self, question: str, options: list[str]) -> tuple[str, float]:
        votes = []
        confidences = []
        for voter_id in range(self.num_voters):
            prompt = f"""You are voter {voter_id}. Question: {question}
Options: {', '.join(f'{i}: {opt}' for i, opt in enumerate(options))}
Which option do you choose? Respond with just the number and your confidence (0-1):"""
            response = self.llm(prompt, temperature=0.5)
            try:
                choice, confidence = response.strip().split()
                votes.append(int(choice))
                confidences.append(float(confidence))
            except (ValueError, IndexError):
                continue

        vote_counts = Counter(votes)
        winner_idx = vote_counts.most_common(1)[0][0]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        agreement = vote_counts[winner_idx] / len(votes) if votes else 0.0
        return options[winner_idx], agreement * avg_confidence

swarm = VoterSwarm(num_voters=5, llm=lambda p, t=0.5: f"0 0.8")
winner, confidence = swarm.vote_on_options(
    "Which caching strategy is best for a read-heavy API?",
    ["Write-through", "Write-behind", "Cache-aside", "Read-through"]
)
print(f"Swarm chose: {winner} (confidence: {confidence:.2f})")
```

---

## Interview Angle

**Q: When would you use a swarm architecture instead of a supervisor-based multi-agent system?**

A: Use a swarm when: (1) you don't know the best approach in advance and need to explore many solutions, (2) the task benefits from diverse perspectives, (3) robustness to individual agent failure is critical (swarms degrade gracefully). Use a supervisor when: (1) the task has a clear decomposition, (2) you need sequential reasoning with dependencies, (3) you need predictable latency. Swarms are for exploration; supervisors are for execution.

**Q: How do you prevent a swarm from converging on a suboptimal solution?**

A: Three strategies. (1) Diversity maintenance: ensure agents explore different regions — use varied temperatures, prompts, or models. (2) Exploration bonus: reward agents that produce novel solutions (not just high-scoring ones). (3) Islands: run multiple sub-swarms in isolation, then cross-pollinate the best solutions. Novelty search — rewarding behavioral diversity rather than just fitness — is a proven technique.

**Q: What emergent behaviors have you observed in LLM agent swarms?**

A: Specialization — even without assigned roles, agents naturally specialize (one becomes good at research, another at synthesis). Consensus — agents converge on similar answers even without explicit communication. Cooperation — agents start building on each other's work in later rounds. The risk: groupthink — once a majority converges, dissenting agents conform, reducing diversity. Mitigation: keep some agents isolated from the consensus signal.

---

## Common Follow-Up Questions

1. **How does swarm size affect performance?**

   More agents increase solution diversity but also cost. The optimal size depends on the problem's complexity. Start with 5-8 agents. Diminishing returns set in after 15-20 agents for most LLM tasks.

2. **What's the difference between a swarm and an ensemble?**

   An ensemble runs models independently and aggregates results (one-shot). A swarm has multiple rounds with information sharing between rounds — agents can build on each other's work. Ensembles are for prediction; swarms are for exploration and refinement.

3. **How do you handle agent conflicts in a swarm?**

   Conflicts are productive — they indicate genuine uncertainty. The arena mechanism resolves conflicts through voting or scoring. If conflicts persist, escalate to a meta-agent that analyzes the disagreement and proposes a synthesis.

4. **Can swarms be combined with other patterns?**

   Yes. A common hybrid: use a swarm to explore solutions in the first phase, then a supervisor to orchestrate execution of the best solution. Or use a swarm within each worker of a supervisor pattern.

5. **What's the computational cost of a swarm?**

   Cost = agents × rounds × per-agent cost. An 8-agent swarm with 3 rounds costs 24× a single LLM call. For expensive models, this adds up fast. Use smaller/cheaper models for exploration and larger models for refinement.

---

## Common Mistakes

- **Confusing swarms with parallel execution**: Running 10 agents in parallel on the same input without information sharing is not a swarm — it's batch processing. Swarms require a feedback mechanism (arena, voting, pheromones) so agents influence each other.
- **No diversity mechanism**: If all agents have identical prompts and temperatures, you get 8 identical solutions for 8× the cost. Ensure diversity through varied configurations.
- **Over-convergence**: The swarm converges on the first decent solution and stops exploring. Monitor diversity and increase exploration pressure when diversity drops below a threshold.
- **Ignoring the cost of the arena**: The arena (evaluation, voting, synthesis) can become the bottleneck. In a 20-agent swarm with 3 rounds, the arena processes 60 solutions. Make evaluation cheap (LLM-as-Judge with a simple rubric) or automated (test execution).
- **Expecting emergence without tuning**: Emergence doesn't happen automatically. You need to design the right local rules, information-sharing protocol, and diversity mechanisms. Start simple, observe the behavior, and iterate.

---

## Connections

- **[Multi-Agent Patterns](multi-agent-patterns.md)**: Swarm architectures are an alternative to structured patterns. Compare with supervisor and hierarchical patterns for coordination style.
- **[Multi-Agent Communication](multi-agent-communication.md)**: Swarms use broadcast and pub/sub communication patterns. The arena is a specialized pub/sub topic.
- **[Multi-Agent Orchestration](multi-agent-orchestration.md)**: Swarm coordination through LangGraph — using state graphs to implement arena and voting mechanisms.
- **[Shared Memory and Consensus](shared-memory-consensus.md)**: The arena pattern is a shared memory system. Consensus protocols determine how the swarm converges on a solution.
- **[Multi-Agent Evaluation](multi-agent-evaluation.md)**: Evaluating swarms requires diversity metrics (solution variety, exploration coverage) in addition to standard quality metrics.
- **[Evolutionary Agents](evolutionary-agents.md)**: Swarms and evolutionary methods share the exploration-exploitation trade-off. PSO is mathematically related to evolutionary strategies.

## Knowledge Check

<div class="quiz" data-questions='[
    {
        "question": "What distinguishes a swarm from simple parallel execution?",
        "options": [
            "Swarm agents run sequentially; parallel execution runs them at the same time",
            "Swarm agents share information through a feedback mechanism; parallel execution is independent",
            "Swarm agents are all identical; parallel execution uses different agents",
            "There is no difference"
        ],
        "correct": 1,
        "explanation": "Parallel execution runs agents independently on the same input — each agent produces a result without knowing about the others. A swarm has an information-sharing mechanism (arena, voting, pheromones) where agents influence each other across rounds. Without feedback, it&#39;s not a swarm — it&#39;s batch processing."
    },
    {
        "question": "In Ant Colony Optimization, what causes shorter paths to be reinforced more strongly?",
        "options": [
            "The algorithm prefers shorter paths by design",
            "Ants complete shorter paths faster, allowing more pheromone deposits per unit time on the short path",
            "Short paths have lower evaporation rates",
            "The heuristic function gives higher weight to shorter paths"
        ],
        "correct": 1,
        "explanation": "Ants that take the short path return to the nest faster and can make another trip sooner. Over time, the short path gets more pheromone deposits per unit time than the long path. Combined with evaporation (which erases infrequently used trails), the colony naturally converges on the shortest path."
    },
    {
        "question": "What is the recommended minimum number of agents in an LLM swarm to get meaningful diversity?",
        "options": [
            "2 agents",
            "5-8 agents",
            "50 agents",
            "100+ agents"
        ],
        "correct": 1,
        "explanation": "With 2 agents, diversity is limited. With 5-8 agents and varied configurations (temperature, prompts), you get meaningful exploration coverage. Beyond 15-20 agents, the diversity gains plateau while cost continues to scale linearly. Start with 5-8 and increase only if the problem space is exceptionally broad."
    },
    {
        "question": "How do you detect and prevent groupthink in an LLM swarm?",
        "options": [
            "Increase the number of debate rounds",
            "Keep some agents isolated from the consensus signal and monitor diversity across rounds",
            "Use a single agent with high temperature",
            "Reduce the swarm size to 3 agents"
        ],
        "correct": 1,
        "explanation": "Groupthink occurs when agents conform to the majority and stop producing diverse solutions. Monitor the diversity of solutions each round — if it drops below a threshold, isolate some agents from the consensus signal or increase their exploration temperature. Isolated agents with different information maintain diversity."
    },
    {
        "question": "What does the evaporation rate control in Ant Colony Optimization?",
        "options": [
            "How fast ants move through the graph",
            "The trade-off between exploration (high evaporation) and exploitation (low evaporation)",
            "The number of ants in the colony",
            "The cost of each edge in the graph"
        ],
        "correct": 1,
        "explanation": "High evaporation makes pheromone trails decay quickly, forcing ants to explore new paths. Low evaporation lets strong trails persist, causing the colony to exploit known good paths. The evaporation rate is the primary control for the exploration-exploitation trade-off in ACO."
    }
]'></div>

## Flashcard Deck

<div class="flashcard-deck" data-deck-id="swarm-architectures" data-cards='[
    {"front": "What is a swarm architecture?", "back": "Many simple agents coordinate through local rules without a central controller. Intelligence emerges from collective behavior."},
    {"front": "What are PSO and ACO?", "back": "Particle Swarm Optimization — particles move toward personal and global best positions. Ant Colony Optimization — ants deposit pheromone on paths, colony converges on shortest path."},
    {"front": "What is the exploration-exploitation trade-off in swarms?", "back": "Exploration: try diverse solutions (high temperature, isolated agents). Exploitation: refine known good solutions (low temperature, consensus). The evaporation rate in ACO and diversity mechanisms control this balance."},
    {"front": "How is a swarm different from an ensemble?", "back": "Ensemble: one-shot aggregation of independent runs. Swarm: multi-round with information sharing between rounds — agents build on each other&#39;s work."},
    {"front": "What is the arena pattern in LLM swarms?", "back": "A shared space where agents post solutions and receive scores/votes. Seeds the next round&#39;s exploration with top solutions. Enables information sharing without direct agent-to-agent communication."},
    {"front": "How do you prevent premature convergence?", "back": "Diversity maintenance (varied temperatures/prompts), novelty search (reward novel solutions), island model (isolated sub-swarms with cross-pollination), and diversity monitoring with adaptive exploration pressure."}
]'></div>
