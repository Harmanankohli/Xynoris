---
title: Graph BFS/DFS Problems
tags:
  - coding
  - dsa
  - graphs
  - bfs
  - dfs
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Graph BFS/DFS Problems

???+ eli5 "🧸 Explain Like I'm 5"
    BFS explores a graph like ripples spreading from a stone dropped in water — all neighbors first, then their neighbors, layer by layer. DFS is like following a single thread through a maze as far as it goes before backtracking. BFS finds the shortest path in an unweighted graph; DFS finds all connected nodes or detects cycles. Both use a queue (BFS) or recursion/stack (DFS) and a "visited" set so you don't loop forever.

## Algorithm Flow

```mermaid
flowchart TD
    Q{"Need Shortest Path<br>or All Nodes?"}
    Q -->|Shortest Path| BFS["BFS: Queue"]
    Q -->|All Nodes| DFS["DFS: Stack/Recursion"]
    BFS --> Visited["Track Visited Set"]
    DFS --> Visited
    Visited --> Map["Clone via Hash Map"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## 6. Clone Graph (Medium)

**Problem:** Deep copy a graph where each node has a list of neighbors.

**Approach:** BFS/DFS with hash map mapping old nodes to cloned nodes.

```python
def clone_graph(node: 'Node | None') -> 'Node | None':
    if not node:
        return None

    cloned = {node: Node(node.val)}
    queue = deque([node])

    while queue:
        curr = queue.popleft()
        for neighbor in curr.neighbors:
            if neighbor not in cloned:
                cloned[neighbor] = Node(neighbor.val)
                queue.append(neighbor)
            cloned[curr].neighbors.append(cloned[neighbor])

    return cloned[node]
```

**Time:** O(V+E) | **Space:** O(V)

---

## 7. Walls and Gates (Medium)

**Problem:** Fill each empty room with its distance to the nearest gate.

**Approach:** Multi-source BFS from all gates simultaneously.

```python
from collections import deque

def walls_and_gates(rooms: list[list[int]]) -> None:
    rows, cols = len(rooms), len(rooms[0])
    queue = deque()

    for r in range(rows):
        for c in range(cols):
            if rooms[r][c] == 0:
                queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and rooms[nr][nc] == 2147483647:
                rooms[nr][nc] = rooms[r][c] + 1
                queue.append((nr, nc))
```

**Time:** O(m·n) | **Space:** O(m·n)

---

## 8. Word Ladder (Hard)

**Problem:** Find the shortest transformation sequence from `beginWord` to `endWord`, changing one character at a time, using only words in `wordList`.

**Approach:** BFS on word transformations. Use a set for O(1) word lookup.

```python
from collections import deque

def ladder_length(begin_word: str, end_word: str, word_list: list[str]) -> int:
    word_set = set(word_list)
    if end_word not in word_set:
        return 0

    queue = deque([(begin_word, 1)])
    visited = {begin_word}

    while queue:
        word, length = queue.popleft()
        for i in range(len(word)):
            for c in 'abcdefghijklmnopqrstuvwxyz':
                new_word = word[:i] + c + word[i+1:]
                if new_word == end_word:
                    return length + 1
                if new_word in word_set and new_word not in visited:
                    visited.add(new_word)
                    queue.append((new_word, length + 1))

    return 0
```

**Time:** O(n·L²) where n = wordList size, L = word length | **Space:** O(n·L)

**Optimization:** Bidirectional BFS — search from both ends, meet in the middle.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key addition to BFS/DFS when applied to graphs versus trees?", "options": ["Graphs use different languages", "Graphs require explicit visited set tracking to handle cycles - without it, BFS/DFS will loop infinitely on cyclic graphs", "BFS/DFS are identical for graphs and trees", "Graphs do not need traversal"], "correct": 1, "explanation": "The critical difference is cycle handling: (1) in trees, no cycles exist so you never revisit nodes - simple recursion works, (2) in graphs, cycles are common (A→B→C→A) - without a visited set, DFS loops infinitely, (3) pattern for graphs: `visited = set(); def dfs(node): if node in visited: return; visited.add(node); for neighbor in graph[node]: dfs(neighbor)`, (4) both BFS and DFS need visited sets in graphs. This is THE key addition from trees to graphs. Forgetting visited tracking is the most common graph bug."}]'></div>

<div class="flashcard-deck" data-deck-id="graph-bfs-dfs" data-cards='[
  {"front": "How do you deep copy a graph with BFS/DFS?", "back": "Use BFS/DFS with a hash map mapping original nodes to cloned nodes. When visiting a node, clone it if not already in the map. For each neighbor, get or create its clone and add to the current clone's neighbor list."},
  {"front": "What is multi-source BFS and when should you use it?", "back": "BFS starting from multiple source nodes simultaneously. Each BFS level represents one time unit or distance. Use for problems like Walls and Gates (distances from nearest gate) or Rotting Oranges (time until all rotten). Enqueue all sources at the start."},
  {"front": "How does bidirectional BFS improve search efficiency?", "back": "Search from both the start and end simultaneously, meeting in the middle. This reduces the branching factor from b^d to 2 * b^(d/2), where b is branching factor and d is distance, significantly reducing the search space."},
  {"front": "What is the visited set pattern for BFS/DFS on graphs?", "back": "Initialize a set with the start node. Before exploring a neighbor, check if it is in visited. If not, add it and explore. This prevents infinite loops in cyclic graphs, the critical difference from tree traversal."},
  {"front": "How do you clone a graph using BFS step by step?", "back": "Start with the source node. Create a clone and store in a hash map. Use a queue for BFS. For each neighbor: if not cloned, clone it, add to queue, then add the clone to the current node's clone neighbor list."}
]'></div>
