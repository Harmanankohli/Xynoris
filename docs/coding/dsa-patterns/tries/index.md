---
title: "Tries"
tags:
  - coding
  - dsa
  - trie
  - prefix-tree
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Tries

## TL;DR

A trie (prefix tree) is a tree-like data structure for efficient string operations. Each node represents a character, and paths from root to node represent prefixes. Tries enable O(m) lookup, insertion, and prefix search where m is the string length — independent of the number of stored strings.

## Decision Flowchart

```mermaid
flowchart TD
    Q{"String<br>Operation?"} --> Prefix{"Prefix /<br>StartsWith Query?"}
    Prefix -->|Yes| TrieUse["Use Trie<br>O(m) per Operation"]
    Prefix -->|No| Exact{"Exact Match<br>Only?"}
    Exact -->|Yes| Hash["Hash Set<br>O(1) Average"]
    Exact -->|No| Auto{"Autocomplete /<br>Word Suggestions?"}
    Auto -->|Yes| TrieDFS["Trie + DFS<br>with Ranking"]
    Auto -->|No| Spell{"Spell Check /<br>Fuzzy Match?"}
    Spell -->|Yes| TrieEdit["Trie + Edit Distance DFS"]
    Spell -->|No| Long{"Longest Common<br>Prefix?"}
    Long -->|Yes| TrieUse

linkStyle default stroke:#888,stroke-width:1.5px;
```

## When to Use This Pattern

| Signal in Problem | Pattern |
|---|---|
| Autocomplete / prefix matching | Trie |
| "StartsWith" queries | Trie |
| Word search / dictionary lookup | Trie |
| Longest common prefix | Trie |
| IP routing (CIDR matching) | Trie (binary trie) |
| Spell checker / edit distance | Trie with DFS |

## Templates

### Basic Trie

```python
class TrieNode:
    __slots__ = ('children', 'is_end')

    def __init__(self):
        self.children = {}  # char -> TrieNode
        self.is_end = False


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True

    def search(self, word: str) -> bool:
        node = self._find_node(word)
        return node is not None and node.is_end

    def starts_with(self, prefix: str) -> bool:
        return self._find_node(prefix) is not None

    def _find_node(self, s: str):
        node = self.root
        for ch in s:
            if ch not in node.children:
                return None
            node = node.children[ch]
        return node
```

### Compressed Trie (Radix Tree)

```python
class RadixNode:
    __slots__ = ('children', 'is_end', 'prefix')

    def __init__(self, prefix: str = ''):
        self.children = {}  # first_char -> RadixNode
        self.is_end = False
        self.prefix = prefix


class RadixTree:
    """Compressed trie — merges single-child chains."""

    def __init__(self):
        self.root = RadixNode()

    def insert(self, word: str) -> None:
        node = self.root
        i = 0
        while i < len(word):
            ch = word[i]
            if ch not in node.children:
                # No matching edge — create new leaf
                child = RadixNode(word[i:])
                child.is_end = True
                node.children[ch] = child
                return

            child = node.children[ch]
            # Find common prefix length
            common = 0
            while (common < len(child.prefix) and
                   i + common < len(word) and
                   child.prefix[common] == word[i + common]):
                common += 1

            if common == len(child.prefix):
                # Full match — continue down
                node = child
                i += common
            else:
                # Partial match — split the edge
                # Create intermediate node
                mid = RadixNode(child.prefix[:common])
                node.children[ch] = mid

                # Adjust existing child
                child.prefix = child.prefix[common:]
                mid.children[child.prefix[0]] = child

                # Insert remaining part of word
                remaining = word[i + common:]
                if remaining:
                    new_child = RadixNode(remaining)
                    new_child.is_end = True
                    mid.children[remaining[0]] = new_child
                else:
                    mid.is_end = True
                return

        node.is_end = True
```

### Autocomplete with DFS

```python
def autocomplete(trie: Trie, prefix: str, limit: int = 5) -> list[str]:
    """Return up to `limit` words starting with `prefix`."""
    node = trie._find_node(prefix)
    if node is None:
        return []

    results = []

    def dfs(node: TrieNode, path: str):
        if len(results) >= limit:
            return
        if node.is_end:
            results.append(path)
        for ch in sorted(node.children):
            dfs(node.children[ch], path + ch)

    dfs(node, prefix)
    return results
```

## Decision Guide

| Scenario | Best Choice |
|---|---|
| Exact word lookup | Hash set (O(1) avg) or Trie (O(m)) |
| Prefix queries ("starts with") | Trie |
| Autocomplete with ranking | Trie + DFS with priority |
| IP address routing | Binary trie |
| Spell checker | Trie + edit-distance DFS |
| Very long strings, few entries | Hash map (trie overhead not worth it) |

## Complexity

| Operation | Time | Space |
|-----------|------|-------|
| Insert | O(m) | O(m) new nodes |
| Search | O(m) | O(1) |
| Prefix search | O(m + k) | k = number of matches |
| Delete | O(m) | O(1) |

Where m = string length. Space: O(N * m * alphabet) worst case, but shared prefixes reduce this significantly.

## Common Mistakes

- **Forgetting `is_end` flag**: Without it, "app" would match a search for "apple" if "apple" was inserted first. The `is_end` flag distinguishes prefixes from complete words.
- **Not handling empty strings**: Decide upfront whether the trie supports empty string insertion.
- **Assuming O(1) lookup**: Trie lookup is O(m), not O(1). For exact-match-only use cases, a hash set is faster.
- **Memory overhead**: Each node has a hash map of children. For small alphabets (lowercase English), an array of 26 is more memory-efficient.
- **Not cleaning up on delete**: Deleting a word may require pruning empty nodes to avoid memory leaks. Simple approach: mark `is_end = False` without pruning.

## Typical Companies

- **Google**: Autocomplete in Search, Android keyboard
- **Amazon**: Product search prefix matching
- **Netflix**: Title search with typo tolerance
- **Cloudflare**: IP routing (binary trie)
- **Microsoft**: Spell checker in Office

## Connections

- **Related:** [Stack](../stack/index.md) — DFS with explicit stack on a trie
- **Related:** String hashing — alternative for exact match
- **Next:** [Trie Patterns](trie-patterns.md) — advanced trie techniques

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When is a Trie (prefix tree) the right data structure?", "options": ["For any string problem", "Use Tries when you need efficient prefix-based operations - autocomplete, prefix search, or detecting words with common prefixes - providing O(m) search where m is word length", "Hash maps are always better", "Tries are rarely useful"], "correct": 1, "explanation": "Tries excel at prefix operations: (1) autocomplete - find all words starting with prefix in O(p + results) where p is prefix length, (2) word search/validation - check if word exists in O(m) where m is word length (vs O(m) hash map lookup but Trie also supports prefix queries), (3) longest common prefix - traverse Trie until branching, (4) spell check/suggestions - find words with similar prefixes. Tries use O(ALPHABET_SIZE × total_characters) space but enable prefix operations that hash maps cannot do efficiently. Use when prefix matching is core requirement."}]'></div>

<div class="flashcard-deck" data-deck-id="tries-index" data-cards='[{"front": "What signal words indicate a trie problem?", "back": "Prefix matching, autocomplete, starts-with queries, word search in a grid, longest common prefix. Any problem needing efficient prefix-based string operations."}, {"front": "When is a trie better than a hash set for string operations?", "back": "When you need prefix queries (startsWith, autocomplete, longest common prefix). Hash sets only support exact match. Trie also gives O(m) lookup independent of dictionary size."}, {"front": "What is the space-time tradeoff of a trie?", "back": "O(N * alphabet) worst-case space but shared prefixes reduce it. O(m) time for insert/search regardless of N. For exact-match-only use cases, hash sets are faster and more space-efficient."}, {"front": "What is the most common trie implementation bug?", "back": "Forgetting the is_end flag. Without it, searching for app would match apple if apple was inserted first. The flag distinguishes prefixes from complete words."}, {"front": "When should you use an array of 26 vs a hash map for trie children?", "back": "Array of 26 is more memory-efficient for lowercase English alphabet. Hash map is better for large alphabets (Unicode) or sparse nodes. Performance difference is negligible for interviews."}]'></div>
