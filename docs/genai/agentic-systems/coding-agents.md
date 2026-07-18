---
title: "Coding Agents"
tags:
  - genai
  - agentic-systems
  - coding-agents
  - swe-bench
  - code-generation
  - verification-loops
  - sandboxing
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Coding Agents

## TL;DR

Coding agents are the most deployed AI agent category for good reason. They write, edit, debug, and refactor code by combining LLM reasoning with a **harness** of tools — file editors, shell commands, search (grep/find), and test runners. Four design elements matter: **harness design** (what tools the agent gets), **repo context strategies** (understanding a large codebase without seeing it all at once), **verification loops** (tests, linters, type checkers as automated reward signals), and **safety** (sandboxing execution, keeping humans in the loop). Coding is uniquely agent-friendly because code is **verifiable** (tests pass or fail), **reversible** (git revert), and **structured** (ASTs, types, linters provide feedback). SWE-bench is the primary benchmark, but its limitations are significant. The best agents hit 30-50% on SWE-bench Verified — impressive, but far from replacing developers.

## Intuition

Coding agents work because programming has a unique property: you can automatically check if the output is correct. Write a function → run the tests → tests pass or fail. This feedback loop lets the agent iterate autonomously, something that's much harder in domains like writing (is this essay good?) or design (does this look right?).

The harness is the agent's "body" — the tools it can use. A good harness gives the agent the same capabilities a human developer has: reading files, editing code, running commands, searching the codebase. The LLM is the "brain" — it decides what to do, the harness executes it.

## How It Works

### Harness Design

The harness defines what the agent can do. A minimal coding agent harness:

| Tool | Description | Implementation |
|------|-------------|----------------|
| **Read** | Read file contents | `cat file.py` or API |
| **Edit** | Modify specific lines | `sed`, diff-apply, or structured edit |
| **Write** | Create new files | `cat > file.py` or API |
| **Search** | Find files/patterns | `grep`, `find`, `rg` |
| **Shell** | Run arbitrary commands | `bash -c "..."` |
| **Test** | Run test suite | `pytest`, `npm test` |

Design decisions:

- **Edit granularity**: Whole-file replacement vs. surgical edits (diff/patch). Surgical edits are cheaper (fewer tokens) but more complex to specify correctly.
- **Shell access**: Full shell gives maximum flexibility but maximum risk. Some systems restrict to a whitelist of commands.
- **Tool description**: The LLM's understanding of tools comes from the tool descriptions in the prompt. Clear, concise descriptions with examples dramatically improve tool use reliability.

```mermaid
flowchart TD
    Task["Task: Fix bug in auth module"] --> Read["Read relevant files"]
    Read --> Search["Search for error pattern"]
    Search --> Think["Reason about root cause"]
    Think --> Edit["Edit source file"]
    Edit --> Test["Run tests"]
    Test -->|Pass| Done["Task complete"]
    Test -->|Fail| Read
    Think -->|Need more context| Search

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Repo Context Strategies

Real codebases are too large to fit in the LLM's context window. Strategies for managing context:

**Full-file approach**: Read entire files that seem relevant. Simple but token-expensive — a 1000-line file uses 1000+ tokens.

**Retrieval-augmented**: Use embeddings or keyword search to find relevant code snippets. Cheaper but may miss context (e.g., a function's caller is in a different file).

**Compression**: Summarize files or functions before including them in context. Preserves token budget but loses detail.

**Hierarchical**: Start with a high-level view (file tree, function signatures), then drill into specific files/functions as needed.

```mermaid
graph TD
    A["Large Codebase\n(100K+ lines)"] --> B["Index\n(file tree, symbols)"]
    B --> C["Relevant Files\n(search results)"]
    C --> D["Key Functions\n(compressed or full)"]
    D --> E["Edit Target\n(full context)"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Best practice in practice**: Start with the error message or test failure. Search for relevant code (grep for function names, error strings). Read the most relevant files fully. If the issue spans multiple files, read each one. The agent should be "lazy" — only read what it needs, but read it fully when it does.

### Verification Loops

The verification loop is what makes coding agents work. Unlike other agent domains, coding has automated, deterministic feedback:

```mermaid
flowchart LR
    Edit["Edit Code"] --> Lint["Lint\n(ruff, eslint)"]
    Lint --> Type["Type Check\n(mypy, pyright)"]
    Type --> Test["Unit Tests\n(pytest, jest)"]
    Test -->|All pass| Int["Integration Tests"]
    Test -->|Fail| Edit
    Int -->|Pass| Done["Done"]
    Int -->|Fail| Edit

linkStyle default stroke:#888,stroke-width:1.5px;
```

Each layer catches different errors:
- **Lint**: Style, unused imports, simple bugs (fast, ~seconds)
- **Type check**: Type errors, missing attributes, wrong argument counts (fast)
- **Unit tests**: Logic errors, edge cases (medium speed)
- **Integration tests**: System-level bugs, API contract violations (slow)

The agent iterates: edit → test → analyze failure → edit again. This loop is the "secret sauce" — the LLM doesn't need to get it right the first time, it just needs to be able to diagnose and fix its own mistakes.

### SWE-bench and Its Limitations

**SWE-bench** evaluates coding agents on real GitHub issues. The agent receives a repository and an issue description, then must produce a patch that resolves the issue. The repository's test suite verifies correctness.

| Benchmark | What It Measures | Limitations |
|-----------|-----------------|-------------|
| **SWE-bench** | Resolving real GitHub issues | Only Python; issues pre-filtered for testability; may have test leakage |
| **SWE-bench Verified** | Human-verified subset | 500 issues; still Python-only; some issues are trivially fixable |
| **HumanEval** | Single-function code generation | Too simple; no repo context; no multi-file edits |
| **MBPP** | Single-function code generation | Similar to HumanEval; no real-world complexity |
| **Devin benchmark** | End-to-end software tasks | Proprietary; not publicly reproducible |

**SWE-bench limitations**:
- **Python-only**: Most issues are from Python repos. Doesn't test JS, Go, Rust, etc.
- **Issue quality**: Many issues have clear reproduction steps and failing tests — easier than real debugging where the bug is unclear.
- **Test leakage**: The agent may have seen the solution during pretraining (data contamination).
- **No design decisions**: SWE-bench tests fixing bugs, not designing systems, writing documentation, or making architectural decisions.
- **Single-issue scope**: Real development involves understanding a codebase over time, not just fixing isolated issues.

### Sandboxing and Execution Safety

Coding agents execute arbitrary code. This is inherently dangerous:

**Sandboxing approaches**:
- **Docker containers**: Each agent runs in an isolated container with restricted filesystem and network access
- **Firejail/bubblewrap**: Lightweight Linux sandboxing for process isolation
- **WebAssembly**: Run untrusted code in a WASM sandbox (limited but very safe)
- **Cloud sandboxes**: E2B, Modal, Fly.io — managed sandbox environments

**What to restrict**:
- Network access (prevent data exfiltration)
- Filesystem scope (only the project directory)
- Process limits (prevent fork bombs)
- Time limits (prevent infinite loops)
- Resource limits (memory, CPU)

### Human-in-the-Loop Patterns

Even the best coding agents need human oversight:

| Pattern | When to Use | Implementation |
|---------|------------|----------------|
| **Plan approval** | Before making changes | Agent presents plan; human approves/rejects |
| **Diff review** | After editing files | Show git diff; human approves before running tests |
| **Test-only autonomy** | For simple, well-tested changes | Agent runs freely if tests pass; halts on failure |
| **Full autonomy** | For low-risk, well-understood tasks | Agent runs end-to-end; human reviews final result |
| **Escalation** | When agent is stuck | Agent asks for help after N failed attempts |

### Why Coding Is Agent-Friendly

Coding has properties that make it uniquely suited to agents:

1. **Verifiable**: Tests provide binary feedback (pass/fail). No ambiguity.
2. **Reversible**: Git makes every change undoable. Agents can experiment freely.
3. **Structured**: ASTs, type systems, and linters provide rich, automated feedback.
4. **Compositional**: Functions, modules, and APIs compose — fixing one part doesn't require understanding everything.
5. **Sandboxable**: Code execution can be isolated without risk to the host system.
6. **Documented**: Code has inline comments, docstrings, and external docs that provide context.

Domains like design, writing, or physical tasks lack most of these properties, which is why coding agents are far ahead of agents in other domains.

## Key Equations

**Agent iteration model** (probability of success after $k$ attempts):

$$P(	ext{success by step } k) = 1 - (1 - p)^k$$

<!-- eli5-skip: explained in prose above -->

where $p$ is the per-iteration success probability (depends on test feedback quality).

???+ eli5 "🧸 Explain Like I'm 5"
    Repeating an attempt eventually pays off, and the formula quantifies that. P is the chance you've succeeded by attempt k, built from the small per-try success chance p. Each new try is one more roll of the dice, so the probability of still failing keeps shrinking. Picture a coding agent working a bike lock it can't see: every edit-and-test run is one spin of the dials. Because it gets many rolls, P climbs toward 1, which is why giving an agent more iterations makes a correct fix almost certain.

**Token budget**:

$$	ext{Cost} = \sum_{i=1}^{N} (c_{	ext{input}} \cdot n_{	ext{input},i} + c_{	ext{output}} \cdot n_{	ext{output},i})$$

<!-- eli5-skip: explained in prose above -->

where $N$ is the number of LLM calls, and $n_{	ext{input}}, n_{	ext{output}}$ are token counts per call.

**Context utilization**:

$$	ext{Utilization} = rac{	ext{relevant tokens in context}}{	ext{total tokens in context}}$$

<!-- eli5-skip: explained in prose above -->

Higher utilization → better decisions per token → fewer iterations needed.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine running a snack bar where every customer costs you ingredients and labor. The cost equation is the total bill: it sums across all N calls, charging the input tokens you listened to and the output tokens you served at their prices to get Cost. The utilization equation asks what fraction of everything you put into the bar was actually useful. If customers ramble about the weather before ordering, those wasted words are irrelevant tokens dragging utilization down. Higher utilization means smarter spending, so the agent needs fewer costly iterations.

## Code Implementation

### Minimal Coding Agent

```python
import subprocess
import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class ToolResult:
    success: bool
    output: str


class CodingAgent:
    """Minimal coding agent with file editing and test running."""

    def __init__(self, llm_client, workspace: str):
        self.llm = llm_client
        self.workspace = workspace
        self.max_iterations = 20

    def read_file(self, path: str) -> ToolResult:
        """Read a file from the workspace."""
        full_path = os.path.join(self.workspace, path)
        try:
            with open(full_path) as f:
                return ToolResult(True, f.read())
        except FileNotFoundError:
            return ToolResult(False, f"File not found: {path}")

    def edit_file(self, path: str, old_string: str, new_string: str) -> ToolResult:
        """Replace old_string with new_string in a file."""
        full_path = os.path.join(self.workspace, path)
        try:
            with open(full_path) as f:
                content = f.read()
            if old_string not in content:
                return ToolResult(False, f"String not found in {path}")
            content = content.replace(old_string, new_string, 1)
            with open(full_path, 'w') as f:
                f.write(content)
            return ToolResult(True, f"Edited {path}")
        except Exception as e:
            return ToolResult(False, str(e))

    def run_tests(self, test_command: str = "pytest") -> ToolResult:
        """Run the test suite."""
        result = subprocess.run(
            test_command.split(),
            cwd=self.workspace,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = result.stdout + result.stderr
        return ToolResult(result.returncode == 0, output)

    def search_code(self, pattern: str) -> ToolResult:
        """Search for a pattern in the codebase."""
        result = subprocess.run(
            ["grep", "-r", "-n", pattern, self.workspace],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return ToolResult(True, result.stdout or "No matches found")

    def plan_and_execute(self, task: str) -> bool:
        """Main agent loop: plan, edit, test, iterate."""
        system_prompt = """You are a coding agent. You have these tools:
- read_file(path): Read a file
- edit_file(path, old_string, new_string): Edit a file
- run_tests(test_command): Run tests
- search_code(pattern): Search for patterns

Think step by step. Use tools to understand the codebase, make changes, and verify them."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ]

        for iteration in range(self.max_iterations):
            # Get LLM response with tool calls
            response = self.llm.chat(messages)
            tool_calls = self._parse_tool_calls(response)

            if not tool_calls:
                # Agent thinks it's done
                return True

            # Execute tool calls
            for call in tool_calls:
                result = self._execute_tool(call)
                messages.append({
                    "role": "tool",
                    "content": f"{'Success' if result.success else 'Error'}: {result.output[:2000]}",
                })

            # Check if tests pass (automatic verification)
            test_result = self.run_tests()
            if test_result.success:
                print(f"Tests pass after {iteration + 1} iterations")
                return True

        print(f"Failed after {self.max_iterations} iterations")
        return False
```

### Test-Driven Agent Verification

```python
def verify_agent_solution(workspace: str, test_file: str) -> dict:
    """Run a comprehensive verification suite on the agent's changes."""
    results = {}

    # 1. Run linting
    lint = subprocess.run(
        ["ruff", "check", workspace],
        capture_output=True, text=True, cwd=workspace,
    )
    results["lint"] = lint.returncode == 0

    # 2. Run type checking
    typecheck = subprocess.run(
        ["mypy", workspace, "--ignore-missing-imports"],
        capture_output=True, text=True, cwd=workspace,
    )
    results["typecheck"] = typecheck.returncode == 0

    # 3. Run unit tests
    tests = subprocess.run(
        ["pytest", test_file, "-v"],
        capture_output=True, text=True, cwd=workspace,
    )
    results["tests"] = tests.returncode == 0
    results["test_output"] = tests.stdout[-2000:]  # last 2000 chars

    # 4. Check git diff
    diff = subprocess.run(
        ["git", "diff", "--stat"],
        capture_output=True, text=True, cwd=workspace,
    )
    results["files_changed"] = diff.stdout.strip()

    return results
```

## Interview Angle

- **"Design a coding assistant agent"** — Harness: read, edit, search, shell, test runner. Context: start from error/test failure, search for relevant code, read files fully. Loop: plan → edit → test → analyze failure → iterate. Safety: sandboxed execution, diff review before applying. Key design choice: how much autonomy vs. human oversight (depends on task risk level).
- **"How do you evaluate coding agents?"** — SWE-bench for real-world issue resolution. HumanEval/MBPP for basic code generation (limited). Internal benchmarks: time-to-solution, iteration count, token cost, and human edit rate (how much does the human need to fix the agent's output). The most important metric is end-to-end task completion, not code quality in isolation.
- **"Why are coding agents more reliable than other agents?"** — Code is verifiable (tests), reversible (git), structured (ASTs, types), and sandboxable (Docker). These properties create a tight feedback loop: the agent can experiment, get automatic feedback, and iterate. Other domains (design, writing, GUI interaction) lack automatic verification, making error correction much harder.
- **"How do you handle repo context for a large codebase?"** — Hierarchical approach: (1) File tree and function signatures for overview. (2) Search (grep/ripgrep) for relevant code based on error messages and keywords. (3) Read relevant files fully — don't compress, you need the detail. (4) If the issue spans multiple files, read each one. The key insight: be lazy about what you read, but thorough when you do read.
- **"What are the limitations of SWE-bench?"** — Python-only, pre-filtered issues (easier than real debugging), potential test leakage from pretraining, no design/architecture tasks, single-issue scope (doesn't test long-term codebase understanding). A 50% SWE-bench score doesn't mean the agent can replace a developer — it means it can fix clearly-described bugs in Python repos with good test suites.
- **"When would you give a coding agent full autonomy?"** — For low-risk, well-understood tasks with good test coverage: adding type annotations, updating dependencies, writing boilerplate, fixing lint errors. Never for: database migrations, security-sensitive code, infrastructure changes, or code without tests. The decision matrix: risk × reversibility × test coverage.

## Common Mistakes

- **Over-relying on the first edit**: The first attempt is often wrong. The power of coding agents is the edit-test-iterate loop. Design the harness to support rapid iteration, not one-shot generation.
- **Poor tool descriptions**: The LLM's tool use quality depends heavily on how tools are described in the prompt. Vague descriptions ("edit a file") lead to misuse. Specific descriptions with examples ("replace the first occurrence of `old_string` with `new_string` in the file at `path`") dramatically improve reliability.
- **Ignoring test quality**: If the test suite is weak (low coverage, no edge cases), the agent can "pass" tests while introducing bugs. The agent's output quality is bounded by the test suite's quality.
- **Not sandboxing**: Running an agent's shell commands on a real machine without isolation is dangerous. Even well-intentioned agents can `rm -rf` the wrong directory or install malicious packages.
- **Evaluating on SWE-bench alone**: SWE-bench measures a narrow skill (fixing described bugs). Real coding involves understanding requirements, designing systems, writing tests, reviewing code, and collaborating with humans. Over-indexing on SWE-bench leads to agents that are good at fixing bugs but bad at software engineering.

## Connections

- **→ [Agent Architectures](agent-architectures.md)**: Coding agents are a specific agent architecture with tool use, planning, and memory.
- **→ [Tool Use](tool-use.md)**: The harness design (read, edit, shell, test) is a tool use problem — how to expose capabilities to the LLM effectively.
- **→ [Computer-Use Agents](computer-use-agents.md)**: Both map perception to actions, but coding agents operate in structured, verifiable environments (code + tests) while computer-use agents operate in unstructured GUIs.
- **→ [Agent Evaluation](../evaluation/agent-evaluation.md)**: SWE-bench is the primary benchmark; trajectory evaluation methods apply to coding agent debugging sessions.
- **→ [Memory and State](memory-and-state.md)**: Coding agents need to maintain context across a multi-file editing session — how to remember what was changed and why.

## Knowledge Check

??? question "Why are coding agents more successful than agents in other domains?"
    Code is uniquely agent-friendly because it's: (1) verifiable — tests provide binary pass/fail feedback, (2) reversible — git makes every change undoable, (3) structured — ASTs, type systems, and linters provide automated feedback, (4) sandboxable — execution can be isolated safely. These properties create a tight feedback loop where the agent can experiment, get automatic feedback, and iterate — something that's much harder in design, writing, or GUI interaction.

??? question "What is the edit-test-iterate loop and why is it critical?"
    The agent makes an edit, runs the test suite, analyzes failures, and edits again. This loop is critical because: (1) the LLM doesn't need to get the solution right the first time — it just needs to diagnose and fix its own mistakes, (2) tests provide automatic, deterministic feedback that doesn't require human judgment, (3) the loop converges — each iteration brings the code closer to passing tests. The agent's power comes from iteration, not one-shot generation.

??? question "What are the main limitations of SWE-bench as a benchmark?"
    (1) Python-only — doesn't test other languages. (2) Pre-filtered issues — easier than real debugging where the bug description is unclear. (3) Potential test leakage — agents may have seen solutions during pretraining. (4) No design tasks — tests bug fixing, not architecture or system design. (5) Single-issue scope — doesn't test long-term codebase understanding or multi-issue development.

??? question "When would you give a coding agent full autonomy vs. requiring human approval?"
    Full autonomy: low-risk tasks with good test coverage (adding type annotations, fixing lint, writing boilerplate). Human approval: high-risk tasks (database migrations, security code, infrastructure) or tasks without tests. The decision matrix is risk × reversibility × test coverage. Low risk + high test coverage = autonomous. High risk + low test coverage = human-in-the-loop.

??? question "How does repo context management affect coding agent performance?"
    A coding agent that reads too little context makes wrong assumptions (e.g., edits a function without knowing its callers). An agent that reads too much wastes tokens and may get confused by irrelevant code. The optimal strategy is hierarchical: start from the error/test failure, search for relevant code, read relevant files fully. The key metric is "context utilization" — the fraction of context tokens that are actually relevant to the task.


## Flashcard Deck

<div class="flashcard-deck" data-deck-id="coding-agents" data-cards='[{"front": "What are the four design elements that make coding agents work?", "back": "Harness design (what tools the agent gets), repo context strategies (understanding a large codebase efficiently), verification loops (edit-test-iterate), and safety sandboxing for code execution."}, {"front": "Why are coding agents more reliable than agents in other domains?", "back": "Code is verifiable with tests providing binary pass-fail feedback, reversible with git, structured with ASTs and linters, and sandboxable in isolated containers. These properties create a tight feedback loop that other domains lack."}, {"front": "What is the edit-test-iterate loop?", "back": "The agent edits code, runs the test suite, analyzes failures, and edits again. This loop converges because tests provide automatic deterministic feedback without human judgment, and the agent does not need to get it right the first time."}, {"front": "What are the main limitations of SWE-bench?", "back": "Python-only, pre-filtered issues with clear reproduction steps that are easier than real debugging, potential test leakage from pretraining data, no design or architecture tasks, and single-issue scope that does not test long-term codebase understanding."}, {"front": "What is context utilization?", "back": "The fraction of context tokens that are actually relevant to the task. Higher utilization means better decisions per token and fewer iterations needed. An agent that reads too much wastes tokens; too little makes wrong assumptions."}, {"front": "How do you handle repo context for large codebases?", "back": "Start from the error message or test failure, search for relevant code using grep, read relevant files fully rather than compressing, and if the issue spans multiple files, read each one. Be lazy about what to read but thorough when you do read."}, {"front": "When would you give a coding agent full autonomy?", "back": "For low-risk tasks with good test coverage: type annotations, lint fixes, boilerplate, and dependency updates. Never for database migrations, security-sensitive code, infrastructure changes, or code without tests."}, {"front": "What is the verification layer hierarchy?", "back": "Lint catches style and simple bugs in seconds. Type check catches type errors in seconds. Unit tests catch logic errors in minutes. Integration tests catch system-level bugs and take the longest."}, {"front": "How do tool descriptions affect agent performance?", "back": "Specific descriptions with examples dramatically improve tool use reliability over vague descriptions. Replace edit a file with replace the first occurrence of old_string with new_string in the file at path."}, {"front": "How does sandboxing protect against code execution risks?", "back": "Run code in Docker containers with no network access, memory limits, read-only filesystem, and strict timeout. For higher security, use gVisor or Firecracker micro-VMs. Log every execution attempt."}]'></div>

