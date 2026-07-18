---
title: "Tree Search Agents"
tags:
  - agentic-systems
  - reasoning
  - search
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Tree Search Agents

## TL;DR

Tree search agents don't commit to a single reasoning path — they explore multiple paths in parallel, evaluate partial solutions, and backtrack when a branch looks unpromising. Three canonical approaches exist: **Tree of Thoughts** (ToT — breadth-first search over reasoning steps), **Monte Carlo Tree Search** (MCTS — bandit-guided exploration with reward estimates), and **Language Agent Tree Search** (LATS — combines MCTS with LLM self-evaluation). The key insight is that a single forward pass through an LLM is a greedy decoder; tree search trades extra tokens for higher reliability on tasks that require exploration — math proofs, code generation, and strategic planning. Expect 5–50x more token usage than greedy decoding, with a corresponding improvement in pass@k accuracy.

**Interview key**: Compare tree search variants, explain when breadth beats depth, and design a search-based reasoning agent.

???+ eli5 "🧸 Explain Like I'm 5"
    You're finding your way out of a maze. The greedy way is to just run forward and turn at the first opening you see — fast, but you might hit a dead end. Tree search is like sending little robots down every path at the same time. When a robot hits a dead end, it comes back and says "don't go that way." You keep the robots that are making progress and stop sending new ones down bad paths. It costs more robots, but you're much more likely to find the exit.

---

## Intuition — The Chess Player Analogy

A chess grandmaster doesn't commit to a move after one second of thought. They explore the tree: "If I move the knight here, they could respond with pawn to e5, then I could castle..." Each line of play is a branch. They evaluate each branch's promise and prune the bad ones. The deeper they search, the better their move — but they have limited time, so they allocate more search to promising branches (MCTS) or prune aggressively (ToT).

Greedy decoding is the amateur who plays the first move that looks decent. Tree search is the grandmaster.

```mermaid
flowchart TD
    subgraph Greedy["Greedy Decoding"]
        A1[Start] --> B1[Path 1]
        B1 --> C1[Path 1 cont.]
        C1 --> D1[Final - maybe wrong]
    end

    subgraph TreeSearch["Tree Search (ToT / LATS)"]
        A2[Start] --> B2[Branch 1]
        A2 --> B3[Branch 2]
        A2 --> B4[Branch 3]
        B2 --> C2[Branch 1a]
        B2 --> C3[Branch 1b]
        B3 --> C4[Branch 2a]
        B3 --> C5[Branch 2b]
        B4 -->|"pruned"| X[Dead end]
        C2 --> D2[Final - correct]
        C3 -->|"pruned"| Y[Low score]
        C5 --> D3[Final - correct]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### 1. Tree of Thoughts (ToT)

ToT (Wei et al., 2022) frames reasoning as a breadth-first or depth-first search over "thoughts" — intermediate reasoning steps.

- **Thought decomposition**: Break the problem into steps (e.g., "next equation to solve," "next character in a crossword").
- **Thought generation**: Generate $k$ candidate next thoughts per state (LLM call or prompt).
- **State evaluation**: Evaluate each state's promise (value head, LLM self-eval, or heuristic).
- **Search algorithm**: BFS (explore $b$ best states per level) or DFS with backtracking.

```text
Level 1: "Step 1 could be A, B, or C"
  ├── A (score 0.8)
  │   ├── A → D (score 0.9)
  │   └── A → E (score 0.3) ← pruned
  ├── B (score 0.6)
  │   └── B → F (score 0.7)
  └── C (score 0.2) ← pruned
```

### 2. Monte Carlo Tree Search (MCTS)

MCTS balances exploration (try unexplored branches) with exploitation (deepen promising branches). Four steps per iteration:

1. **Selection**: Walk down the tree using Upper Confidence Bound (UCB): $Q(s, a) + c \cdot \sqrt{\frac{\ln N(s)}{N(s, a)}}$ where $Q$ is the average reward, $N$ is visit count, and $c$ controls exploration.
2. **Expansion**: Add a new child node for an untried action.
3. **Simulation**: Roll out from the new node to a terminal state (using a fast policy or LLM).
4. **Backpropagation**: Update $Q$ and $N$ for all nodes on the path.

```mermaid
flowchart LR
    subgraph Selection["1. Selection"]
        S1[Root] --> S2[Best child (UCB)]
        S2 --> S3[Continue down tree]
    end
    subgraph Expansion["2. Expansion"]
        S3 --> E1[Add new node]
    end
    subgraph Simulation["3. Simulation"]
        E1 --> Sim1[Rollout to terminal]
        Sim1 --> Sim2[Get reward]
    end
    subgraph Backprop["4. Backpropagation"]
        Sim2 --> B1[Update all nodes<br/>in path]
        B1 --> S1
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 3. LATS — Language Agent Tree Search

LATS (Zhou et al., 2024) adapts MCTS specifically for LLM agents. The key innovation: the LLM serves as both the policy (generating actions) and the value function (evaluating states). This eliminates the need for a separate simulation policy.

```python
# LATS selection: balance exploration vs. exploitation
def ucb_score(node, parent_visits, c=1.41):
    if node.visits == 0:
        return float("inf")  # Always try untried nodes
    exploitation = node.value / node.visits
    exploration = c * math.sqrt(math.log(parent_visits) / node.visits)
    return exploitation + exploration
```

---

## Key Equations

### UCB Exploration Bound

The UCB score for selecting which child node to explore:

$$\text{UCB}(s, a) = Q(s, a) + c \cdot \sqrt{\frac{\ln N(s)}{N(s, a)}}$$

<!-- eli5-skip: explained in prose above -->

Read this as: pick the child with the highest average reward plus an exploration bonus. The bonus shrinks as you visit the child more often ($N(s, a)$ in the denominator), forcing the algorithm to eventually try all children.

| Symbol | Meaning |
|---|---|
| $Q(s, a)$ | Average reward observed for action $a$ from state $s$ |
| $N(s)$ | Total number of times state $s$ was visited |
| $N(s, a)$ | Number of times action $a$ was taken from $s$ |
| $c$ | Exploration constant (typical: $\sqrt{2} \approx 1.41$) |

**Mini-example:** Two actions from root. Action A: Q=0.8, visited 10 times. Action B: Q=0.5, visited 2 times. N(root) = 12. UCB(A) = 0.8 + 1.41 * sqrt(ln(12)/10) = 0.8 + 0.47 = 1.27. UCB(B) = 0.5 + 1.41 * sqrt(ln(12)/2) = 0.5 + 1.17 = 1.67. Action B is chosen despite lower Q because it needs more exploration.

???+ eli5 "🧸 Explain Like I'm 5"
    You're at an ice cream shop with two flavors you haven't tried. One flavor (chocolate) you've tried 10 times and it was always good. Another flavor (mango) you've only tried twice but it was okay. The UCB formula says: "Try the mango! You haven't tried it enough to know if it's actually better than chocolate." It adds a bonus for flavors you haven't explored much.

### Value of Tree Search Over Greedy

The improvement in expected reward from tree search with branching factor $b$ and depth $d$:

$$P(\text{correct} \mid b, d) \geq 1 - (1 - p_{\text{step}})^{b^d}$$

<!-- eli5-skip: explained in prose above -->

where $p_{\text{step}}$ is the probability a single random path finds the correct answer.

| Symbol | Meaning |
|---|---|
| $b$ | Branching factor (candidates per step) |
| $d$ | Search depth (steps) |
| $p_{\text{step}}$ | Per-step accuracy of the LLM |

**Mini-example:** If a single path has 40% accuracy ($p_{\text{step}}^{d}$) over 3 steps, then $b=2$, $d=3$ gives $1 - (1 - 0.4)^{8} = 1 - 0.6^8 \approx 0.98$.

???+ eli5 "🧸 Explain Like I'm 5"
    If one guess at the right answer works 40% of the time, trying 8 different guesses means you'll almost never miss — about 98% success. That's the power of thinking of many ideas instead of just one.

---

## Code Implementation

### Tree of Thoughts with BFS

```python
import json
from openai import OpenAI
from typing import List, Dict, Any

client = OpenAI()

class TreeOfThoughts:
    def __init__(self, max_branches: int = 3, max_depth: int = 5):
        self.max_branches = max_branches
        self.max_depth = max_depth

    def generate_thoughts(self, state: str, step: int) -> List[str]:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": (
                    f"Generate up to {self.max_branches} diverse next steps "
                    f"for solving this problem. Be creative — explore different approaches."
                )},
                {"role": "user", "content": f"Current progress (step {step}): {state}"},
            ],
        )
        text = resp.choices[0].message.content
        thoughts = [t.strip() for t in text.split("\n") if t.strip()]
        return thoughts[:self.max_branches]

    def evaluate_state(self, state: str) -> float:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": (
                    "Rate the promise of this solution state from 0.0 (hopeless) to 1.0 (correct)."
                )},
                {"role": "user", "content": f"Solution state: {state}"},
            ],
        )
        return float(resp.choices[0].message.content.strip())

    def bfs(self, problem: str) -> str:
        # BFS over thought tree
        frontier = [(problem, 0, [])]  # (state, depth, path)

        while frontier:
            state, depth, path = frontier.pop(0)

            if depth >= self.max_depth:
                return self.synthesize_answer(path)

            thoughts = self.generate_thoughts(state, depth + 1)
            scored = [(self.evaluate_state(t), t) for t in thoughts]
            scored.sort(reverse=True)

            # Keep only top-branches
            for score, thought in scored[:self.max_branches]:
                if score > 0.8:
                    # High confidence — return this path
                    return self.synthesize_answer(path + [thought])
                frontier.append((thought, depth + 1, path + [thought]))

        return self.synthesize_answer(path)

    def synthesize_answer(self, path: List[str]) -> str:
        full = "\n".join(path)
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": f"Synthesize the final answer from:\n{full}"}],
        )
        return resp.choices[0].message.content

tot = TreeOfThoughts(max_branches=3, max_depth=4)
answer = tot.bfs("Design an algorithm to find the k-th largest element in an array")
print(answer)
```

### MCTS Agent with UCB Selection

```python
import math
import random
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class MCTSNode:
    state: str
    parent: Optional["MCTSNode"] = None
    children: List["MCTSNode"] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    untried_actions: List[str] = field(default_factory=list)

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def best_child(self, c: float = 1.41) -> "MCTSNode":
        def ucb(node: MCTSNode) -> float:
            if node.visits == 0:
                return float("inf")
            exploit = node.value / node.visits
            explore = c * math.sqrt(math.log(self.visits) / node.visits)
            return exploit + explore
        return max(self.children, key=ucb)

    def update(self, reward: float):
        self.visits += 1
        self.value += reward

class MCTSAgent:
    def __init__(self, llm_fn, eval_fn, iterations: int = 50):
        self.llm_fn = llm_fn  # LLM action generator
        self.eval_fn = eval_fn  # State evaluator
        self.iterations = iterations

    def search(self, root_state: str) -> str:
        root = MCTSNode(state=root_state)
        root.untried_actions = self.llm_fn(root_state)

        for _ in range(self.iterations):
            node = self._select(root)
            if not node.is_fully_expanded():
                node = self._expand(node)
            reward = self._simulate(node)
            self._backpropagate(node, reward)

        best_child = root.best_child(c=0)  # Pure exploitation
        return best_child.state

    def _select(self, node: MCTSNode) -> MCTSNode:
        while node.is_fully_expanded() and node.children:
            node = node.best_child()
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        action = node.untried_actions.pop()
        child = MCTSNode(state=action, parent=node)
        child.untried_actions = self.llm_fn(action)
        node.children.append(child)
        return child

    def _simulate(self, node: MCTSNode) -> float:
        return self.eval_fn(node.state)

    def _backpropagate(self, node: MCTSNode, reward: float):
        while node is not None:
            node.update(reward)
            node = node.parent
```

---

## Interview Angle

Interviewers probe tree search to test your understanding of the reasoning-exploration trade-off and when to pay the token tax.

!!! info "What Interviewers Want to Hear"
    - **When to search**: Tasks with clear intermediate evaluation criteria (math proofs, code, puzzles). Avoid search for open-ended creative tasks.
    - **Search vs. compute budget**: 50× more tokens for a 10× accuracy gain can be worth it for high-stakes tasks but not for simple Q&A.
    - **Pruning strategy**: Bad pruning kills good branches; no pruning explodes the tree. The evaluation function is the most critical design decision.

**Common question phrasings:**

1. "Design an agent that proves mathematical theorems. Why would you use tree search instead of greedy decoding?"
2. "Compare ToT with MCTS for an LLM agent. When does each work better?"
3. "Your tree search agent keeps pruning the correct branch. How do you diagnose and fix this?"
4. "How does LATS differ from standard MCTS in its use of the LLM?"
5. "Walk me through the UCB formula and explain how the exploration constant affects search behavior."
6. "Your agent has a budget of 10,000 tokens per query. Design a tree search strategy that maximizes output quality within this constraint."
7. "Compare tree search agents to Reflexion-style iterative refinement. When is each approach better?"
8. "How would you parallelize tree search across multiple LLM calls?"

## Common Mistakes

- **Pruning too aggressively**: The evaluator gives low scores to novel but correct approaches. Use calibrated evaluation prompts and consider keeping a "low confidence" buffer.
- **No exploration budget**: The tree grows unbounded. Cap total nodes, total token spend, or wall-clock time before falling back to greedy decoding.
- **Shallow depth**: The task needs 10 reasoning steps but max_depth=3 means no correct path exists. Set depth based on task complexity analysis.
- **Ignoring the value of the journey**: MCTS backpropagates reward from leaf to root. If intermediate states are hard to evaluate, use outcome-based rewards (did the final answer pass tests?) rather than process-based.
- **Deterministic LLM responses**: Low temperature produces the same thought at every node, collapsing the tree. Use temperature >= 0.7 for thought generation and a separate low-temperature evaluator.

## Connections

- **Prerequisite:** [Agent Architectures](agent-architectures.md) — Tree search extends the Deep Agent pattern with structured exploration.
- **Related:** [Reflection Patterns](reflection-patterns.md) — Tree search uses evaluation as its reflection mechanism but explores breadth rather than iterating on one path.
- **Related:** [Verbal RL & Reflexion](verbal-rl-reflexion.md) — Both use evaluation signals to improve, but tree search explores in parallel while Reflexion iterates in sequence.
- **Next:** [Deep Research Agents](deep-research-agents.md) — Production research agents combine tree search with retrieval and reflection.
- **Papers:** [Tree of Thoughts](https://arxiv.org/abs/2305.10601) — Wei et al., 2022. [LATS](https://arxiv.org/abs/2310.04406) — Zhou et al., 2024.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental advantage of tree search over greedy decoding for LLM agents?", "options": ["Tree search is always faster than greedy decoding", "Tree search explores multiple reasoning paths in parallel, reducing the chance of committing to a dead-end path", "Tree search uses fewer tokens than greedy decoding", "Tree search works without an LLM"], "correct": 1, "explanation": "Greedy decoding commits to a single path — if that path hits a dead end, the answer is wrong. Tree search explores multiple paths simultaneously, evaluates each for promise, and backtracks from dead ends. The cost is 5-50x more tokens for better pass@k accuracy."}, {"question": "In the UCB formula used by MCTS, what does the exploration term do?", "options": ["It reduces the score of promising nodes to prevent overfitting", "It adds a bonus to nodes that haven&#39;t been visited often, forcing the search to explore untried branches", "It penalizes nodes with high variance", "It adjusts the reward based on response time"], "correct": 1, "explanation": "The exploration term c * sqrt(ln N(parent) / N(child)) adds a bonus to children with few visits. As N(child) grows, the bonus shrinks. This ensures the search eventually explores all branches rather than greedily exploiting the first good one it finds."}, {"question": "What is the main risk of pruning branches in tree search?", "options": ["The tree grows too large", "The correct solution may be in a pruned branch because the evaluation function was wrong", "Pruning is computationally more expensive than not pruning", "Pruning only works with BFS, not MCTS"], "correct": 1, "explanation": "If the evaluation function gives a low score to a correct but unusual solution path, that path gets pruned. This is especially dangerous early in search when states are incomplete. Mitigate by keeping a low-confidence buffer or using higher temperature for diverse thought generation."}, {"question": "How does LATS differ from standard MCTS?", "options": ["LATS uses the LLM as both the policy and value function, eliminating the need for a separate simulation policy", "LATS doesn&#39;t use UCB for selection", "LATS only explores one branch at a time", "LATS requires a separate trained value head"], "correct": 0, "explanation": "Standard MCTS uses a fast, separate simulation policy for rollouts. LATS replaces this with the LLM serving dual roles: it generates actions (policy) and evaluates states (value function). This is more expensive per node but eliminates the simulation policy engineering effort."}, {"question": "When should you prefer BFS over DFS in a Tree of Thoughts implementation?", "options": ["BFS is always better than DFS", "When all paths are roughly the same length and you have parallel compute to evaluate states at each level", "When the solution depth is unpredictable and memory is constrained", "BFS is preferred for creative writing, DFS for math problems"], "correct": 1, "explanation": "BFS explores all branches at the current depth before going deeper. This is ideal when: (1) you can parallel-evaluate states at each level, (2) the branching factor is manageable, and (3) you want to maximize solution diversity. DFS is better when memory is limited and the solution is deep."}]'></div>

