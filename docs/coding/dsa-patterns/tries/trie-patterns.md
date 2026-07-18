---
title: Trie Patterns
tags:
  - coding
  - dsa
  - tries
  - "difficulty: medium"
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Trie Patterns

## Algorithm Flow

```mermaid
flowchart TD
    Insert["Insert Word"] --> Traverse["Traverse Characters"]
    Traverse --> Check{"Node Exists?"}
    Check -->|No| Create["Create New Node"]
    Check -->|Yes| Next["Move to Next"]
    Create --> Next
    Next --> End{"All Chars?"}
    End -->|No| Traverse
    End -->|Yes| Mark["Mark as Word End"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Pattern Overview

A **trie** (prefix tree) is a tree-like data structure for efficient string operations. Each node represents a character, and paths from root to marked nodes form stored words.

???+ eli5 "🧸 Explain Like I'm 5"
    A trie is like an autocomplete tree. Type "ca" and it instantly shows "cat," "car," "castle" — because all words starting with "ca" live in the same branch. Each letter in a word is one level deeper in the tree. Inserting "cat" means: follow the 'c' branch, then the 'a' branch, then add a 't' node with a "word ends here" flag. Lookup and prefix search are O(word length), not O(dictionary size).

**When to use:** Prefix search, autocomplete, word validation, word break problems.

## TrieNode Structure

```python
class TrieNode:
    def __init__(self):
        self.children = {}  # char -> TrieNode
        self.is_end = False
```

---

## 1. Implement Trie (Prefix Tree) (Medium)

**Problem:** Implement a trie with `insert`, `search`, and `startsWith`.

```python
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
        node = self._find(word)
        return node is not None and node.is_end

    def starts_with(self, prefix: str) -> bool:
        return self._find(prefix) is not None

    def _find(self, prefix: str) -> TrieNode | None:
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return None
            node = node.children[ch]
        return node
```

**Time:** O(L) per operation where L = word length | **Space:** O(N·L) total for N words

**ML connection:** Tokenizer vocabulary storage, autocomplete in search systems, prefix-based feature matching.

---

## 2. Design Add and Search Words Data Structure (Medium)

**Problem:** Support `addWord` and `search` where `search` supports `.` as a wildcard matching any single character.

```python
class WordDictionary:
    def __init__(self):
        self.root = TrieNode()

    def add_word(self, word: str) -> None:
        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True

    def search(self, word: str) -> bool:
        return self._dfs(word, 0, self.root)

    def _dfs(self, word: str, i: int, node: TrieNode) -> bool:
        if i == len(word):
            return node.is_end
        if word[i] == '.':
            return any(self._dfs(word, i + 1, child) for child in node.children.values())
        if word[i] not in node.children:
            return False
        return self._dfs(word, i + 1, node.children[word[i]])
```

**Time:** O(L) for add, O(26^L) worst case for search with wildcards | **Space:** O(N·L)

---

## 3. Word Search II (Hard)

**Problem:** Given a 2D board and a list of words, find all words that can be formed by adjacent cells.

**Approach:** Build a trie from the word list, then DFS on the board using the trie for efficient pruning.

```python
def find_words(board: list[list[str]], words: list[str]) -> list[str]:
    # Build trie
    root = TrieNode()
    for word in words:
        node = root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True
        node.word = word  # store the word at the end node

    rows, cols = len(board), len(board[0])
    result = set()

    def dfs(r: int, c: int, node: TrieNode) -> None:
        if r < 0 or r >= rows or c < 0 or c >= cols:
            return
        ch = board[r][c]
        if ch == '#' or ch not in node.children:
            return

        node = node.children[ch]
        if node.is_end:
            result.add(node.word)

        board[r][c] = '#'  # mark visited
        dfs(r+1, c, node)
        dfs(r-1, c, node)
        dfs(r, c+1, node)
        dfs(r, c-1, node)
        board[r][c] = ch  # unmark

    for r in range(rows):
        for c in range(cols):
            dfs(r, c, root)

    return list(result)
```

**Time:** O(m·n·4^L) but trie pruning makes it practical | **Space:** O(N·L) for trie

**Key optimization:** The trie allows us to stop exploring a path immediately when no word has the current prefix. This is much faster than searching for each word independently.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the implementation pattern for Trie insert and search operations?", "options": ["Tries use arrays", "Each TrieNode has a children map (char→node) and an end-of-word flag; insert walks the tree creating nodes as needed, search walks verifying all characters exist", "Tries are the same as binary trees", "Tries do not need end-of-word markers"], "correct": 1, "explanation": "Trie implementation: (1) TrieNode structure - `children: dict[char→TrieNode]`, `is_end_of_word: bool`, (2) insert - start at root, for each char: if child does not exist create it, move to child, mark final node as end-of-word, O(m) where m is word length, (3) search - start at root, for each char: if child does not exist return False, move to child, return node.is_end_of_word, O(m), (4) prefix search - same as search but do not check is_end_of_word. The end-of-word flag distinguishes prefixes from complete words (e.g., &#39;app&#39; is a prefix of &#39;apple&#39;, both exist in Trie but only &#39;apple&#39; has flag set if only &#39;apple&#39; was inserted)."}]'></div>

<div class="flashcard-deck" data-deck-id="trie-patterns" data-cards='[
  {"front": "What is a trie and when should you use one?", "back": "A trie is a prefix tree for efficient string operations. Use for prefix search, autocomplete, word validation, word break problems. O(L) per operation where L is word length."},
  {"front": "What is the TrieNode structure?", "back": "TrieNode has a children dictionary (char -> TrieNode) and an is_end_of_word boolean flag. The root node is empty. Each character in a word is a level deeper in the tree."},
  {"front": "How do you handle wildcard search in a trie?", "back": "Use DFS at the wildcard position. Instead of looking up the character in children, iterate over all children and recurse for each one. Wildcard '.' matches any single character."},
  {"front": "How does the Word Search II optimization work?", "back": "Build a trie from all words. During board DFS, check if the current prefix exists in the trie. If not, prune the path. This avoids searching for each word independently."},
  {"front": "What distinguishes a trie from a hash set for word storage?", "back": "Trie supports prefix search (starts_with) in O(L) time. Hash set requires O(N) to find all words with a prefix. Trie also uses less memory for words with common prefixes."}
]'></div>
