#!/usr/bin/env python3
"""
Frozen-content verifier for style rewrites.

Given a base git ref and a list of changed .md files, extracts frozen content
classes (LaTeX math, code blocks, mermaid blocks, YAML frontmatter, link targets)
and reports any differences between the base and working-tree versions.

Usage:
    python scripts/check_frozen_content.py --base main file1.md file2.md ...
    python scripts/check_frozen_content.py --base main --allow-frontmatter-field last_reviewed file.md
    python scripts/check_frozen_content.py --self-test

Exit code 0 = no frozen content changed, 1 = at least one difference found.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import yaml
from pathlib import Path
from typing import NamedTuple
from collections import Counter


# ──────────────────────────────────────────────
# Frozen-content extractors
# ──────────────────────────────────────────────

# Display math: $$...$$
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
# Inline math: $...$  (avoid matching $$ by requiring non-{$, whitespace} after $)
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)")
# Fenced code blocks: ```...``` optionally with language tag
_FENCE_RE = re.compile(r"^(`{3,})(.*)$([\s\S]*?)^\1", re.MULTILINE)
# Mermaid blocks: ```mermaid ... ```
_MERMAID_RE = re.compile(r"^```mermaid\s*$([\s\S]*?)^```", re.MULTILINE)
# Internal/external links: [text](target)
_LINK_RE = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)]+)\)")
# YAML frontmatter: --- ... ---
_FM_RE = re.compile(r"^---\s*\n(.*?)\n---", re.DOTALL)


class FrozenContent(NamedTuple):
    display_math: list[str]
    inline_math: list[str]
    code_blocks: list[str]
    mermaid_blocks: list[str]
    frontmatter: str | None
    link_targets: Counter


def extract_frozen(text: str) -> FrozenContent:
    display_math = [m.group(0) for m in _DISPLAY_MATH_RE.finditer(text)]
    inline_math = [m.group(0) for m in _INLINE_MATH_RE.finditer(text)]

    code_blocks = [m.group(0) for m in _FENCE_RE.finditer(text)]

    mermaid_blocks = [m.group(0) for m in _MERMAID_RE.finditer(text)]

    fm_match = _FM_RE.search(text)
    frontmatter = fm_match.group(1).strip() if fm_match else None

    link_targets = Counter(m.group(2) for m in _LINK_RE.finditer(text))

    return FrozenContent(display_math, inline_math, code_blocks, mermaid_blocks,
                         frontmatter, link_targets)


# ──────────────────────────────────────────────
# Diff reporting
# ──────────────────────────────────────────────

class FrozenDiff(NamedTuple):
    file: str
    category: str
    detail: str


def compare_frozen(file_rel: str,
                   base_text: str | None,
                   current_text: str) -> list[FrozenDiff]:
    if base_text is None:
        return [FrozenDiff(file_rel, "missing", "File does not exist at base ref")]

    base = extract_frozen(base_text)
    current = extract_frozen(current_text)
    diffs: list[FrozenDiff] = []

    # Compare display math
    if base.display_math != current.display_math:
        for i, (b, c) in enumerate(zip(base.display_math, current.display_math)):
            if b != c:
                diffs.append(FrozenDiff(file_rel, "display-math",
                                        f"Equation {i+1} differs:\n  base:    {b[:80]}\n  current: {c[:80]}"))
        if len(base.display_math) > len(current.display_math):
            for i in range(len(current.display_math), len(base.display_math)):
                diffs.append(FrozenDiff(file_rel, "display-math",
                                        f"Equation {i+1} missing from current:\n  {base.display_math[i][:80]}"))
        elif len(current.display_math) > len(base.display_math):
            for i in range(len(base.display_math), len(current.display_math)):
                diffs.append(FrozenDiff(file_rel, "display-math",
                                        f"Equation {i+1} added in current:\n  {current.display_math[i][:80]}"))

    # Compare inline math
    # Allow additions (new prose may reference symbols per Rule 12), but flag removals
    base_inline_set = set(base.inline_math)
    cur_inline_set = set(current.inline_math)
    removed = base_inline_set - cur_inline_set
    if removed:
        diffs.append(FrozenDiff(file_rel, "inline-math",
                                f"Original inline math removed: {len(removed)} span(s)"))

    # Compare code blocks
    if base.code_blocks != current.code_blocks:
        # Only report counts — code blocks are large
        if len(base.code_blocks) != len(current.code_blocks):
            diffs.append(FrozenDiff(file_rel, "code-block",
                                    f"Code block count changed: {len(base.code_blocks)} → {len(current.code_blocks)}"))
        else:
            for i, (b, c) in enumerate(zip(base.code_blocks, current.code_blocks)):
                if b != c:
                    diffs.append(FrozenDiff(file_rel, "code-block",
                                            f"Code block {i+1} differs (first 80 chars shown)\n  base:    {b[:80]}\n  current: {c[:80]}"))

    # Compare mermaid blocks
    if base.mermaid_blocks != current.mermaid_blocks:
        if len(base.mermaid_blocks) != len(current.mermaid_blocks):
            diffs.append(FrozenDiff(file_rel, "mermaid",
                                    f"Mermaid block count changed: {len(base.mermaid_blocks)} → {len(current.mermaid_blocks)}"))
        else:
            for i, (b, c) in enumerate(zip(base.mermaid_blocks, current.mermaid_blocks)):
                if b != c:
                    diffs.append(FrozenDiff(file_rel, "mermaid",
                                            f"Mermaid block {i+1} differs"))

    # Compare frontmatter
    if base.frontmatter != current.frontmatter:
        diffs.append(FrozenDiff(file_rel, "frontmatter",
                                "Frontmatter differs"))

    # Compare link targets (multiset)
    if base.link_targets != current.link_targets:
        added = current.link_targets - base.link_targets
        removed = base.link_targets - current.link_targets
        parts = []
        if added:
            parts.append(f"added: {dict(added)}")
        if removed:
            parts.append(f"removed: {dict(removed)}")
        diffs.append(FrozenDiff(file_rel, "link-target",
                                f"Link targets changed: {'; '.join(parts)}"))

    return diffs


# ──────────────────────────────────────────────
# Git helpers
# ──────────────────────────────────────────────

def get_base_text(git_ref: str, filepath: Path) -> str | None:
    """Return the file content at *git_ref*, or None if the file didn't exist then."""
    try:
        # git show expects paths relative to the repo root
        repo_root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        rel_path = os.path.relpath(filepath, repo_root)
        result = subprocess.run(
            ["git", "show", f"{git_ref}:{rel_path}"],
            capture_output=True, text=True, check=False, timeout=30,
        )
        if result.returncode == 0:
            return result.stdout
        return None
    except (subprocess.SubprocessError, OSError):
        return None


# ──────────────────────────────────────────────
# Self-test
# ──────────────────────────────────────────────

_SELF_TEST_FIXTURES = {
    "unchanged.md": (
        "---\ntitle: Test\n---\n\nSome prose with $E=mc^2$ inline math.\n\n$$x = 5$$"
    ),
    "math_mutated.md": (
        "---\ntitle: Test\n---\n\nSome prose.\n\n$$x = 10$$  # changed from x = 5"
    ),
    "prose_only.md": (
        "---\ntitle: Test\n---\n\nThis is just prose that has been rewritten nicely.\n"
        "The equation $$x = 5$$ is the same."
    ),
}

_SELF_TEST_BASE = {
    "unchanged.md": (
        "---\ntitle: Test\n---\n\nSome prose with $E=mc^2$ inline math.\n\n$$x = 5$$"
    ),
    "math_mutated.md": (
        "---\ntitle: Test\n---\n\nSome prose.\n\n$$x = 5$$"
    ),
    "prose_only.md": (
        "---\ntitle: Test\n---\n\nThis is old prose.\n\nThe equation $$x = 5$$ is the same."
    ),
}


def run_self_test() -> int:
    failures = 0

    # Test 1: unchanged file — should pass
    diffs = compare_frozen("unchanged.md",
                           _SELF_TEST_BASE["unchanged.md"],
                           _SELF_TEST_FIXTURES["unchanged.md"])
    if diffs:
        print("FAIL: unchanged.md produced diffs:")
        for d in diffs:
            print(f"  {d.category}: {d.detail}")
        failures += 1
    else:
        print("  ✓ unchanged.md: no diffs (expected)")

    # Test 2: math mutated — should fail
    diffs = compare_frozen("math_mutated.md",
                           _SELF_TEST_BASE["math_mutated.md"],
                           _SELF_TEST_FIXTURES["math_mutated.md"])
    math_diffs = [d for d in diffs if d.category == "display-math"]
    if not math_diffs:
        print("FAIL: math_mutated.md should have detected display-math change")
        failures += 1
    else:
        print(f"  ✓ math_mutated.md: caught {len(math_diffs)} display-math diff(s) (expected)")

    # Test 3: prose only — should pass (math unchanged)
    diffs = compare_frozen("prose_only.md",
                           _SELF_TEST_BASE["prose_only.md"],
                           _SELF_TEST_FIXTURES["prose_only.md"])
    math_diffs = [d for d in diffs if d.category in ("display-math", "inline-math")]
    if math_diffs:
        print("FAIL: prose_only.md should have no math diffs:")
        for d in math_diffs:
            print(f"  {d.category}: {d.detail}")
        failures += 1
    else:
        print("  ✓ prose_only.md: no math diffs (expected)")

    # Test 4: extract_frozen basics
    text = "---\ntitle: Hi\ntags: [a]\n---\n\nBody with $a=b$.\n\n$$c=d$$\n\n```python\nprint(1)\n```\n\n```mermaid\ngraph TD\nA-->B\n```\n\n[link](target)"
    fc = extract_frozen(text)
    checks = [
        (len(fc.display_math) == 1, f"display_math count: {len(fc.display_math)} (expected 1)"),
        (len(fc.inline_math) == 1, f"inline_math count: {len(fc.inline_math)} (expected 1)"),
        (len(fc.code_blocks) == 2, f"code_blocks count: {len(fc.code_blocks)} (expected 2 — python + mermaid)"),
        (len(fc.mermaid_blocks) == 1, f"mermaid_blocks count: {len(fc.mermaid_blocks)} (expected 1)"),
        (fc.frontmatter is not None, "frontmatter should not be None"),
        (fc.link_targets.get("target") == 1, f"link_targets: {fc.link_targets}"),
    ]
    for ok, msg in checks:
        if not ok:
            print(f"FAIL: {msg}")
            failures += 1
        else:
            print(f"  ✓ {msg}")

    print()
    if failures:
        print(f"SELF-TEST FAILED: {failures} failure(s)")
        return 1
    else:
        print("All self-tests passed.")
        return 0


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify frozen content classes haven't changed against a git base."
    )
    parser.add_argument("--base", help="Git ref to compare against (e.g., main)")
    parser.add_argument("--allow-frontmatter-field", action="append", default=[],
                        help="Frontmatter field allowed to change (e.g., last_reviewed)")
    parser.add_argument("--self-test", action="store_true",
                        help="Run built-in self-tests and exit")
    parser.add_argument("files", nargs="*", help="Markdown files to check")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.base:
        print("ERROR: --base is required (or use --self-test)", file=sys.stderr)
        return 1

    if not args.files:
        print("No files specified — nothing to check.", file=sys.stderr)
        return 0

    all_diffs: list[FrozenDiff] = []

    for file_arg in args.files:
        filepath = Path(file_arg).resolve()
        if not filepath.is_file():
            all_diffs.append(FrozenDiff(file_arg, "error", "File not found"))
            continue

        current_text = filepath.read_text(encoding="utf-8")
        base_text = get_base_text(args.base, filepath)

        diffs = compare_frozen(file_arg, base_text, current_text)

        # Filter frontmatter diffs for allowed fields
        if diffs and args.allow_frontmatter_field:
            filtered: list[FrozenDiff] = []
            for d in diffs:
                if d.category == "frontmatter" and args.allow_frontmatter_field:
                    # Re-check frontmatter with the allowed fields stripped
                    base_fm = extract_frozen(base_text).frontmatter if base_text else None
                    cur_fm = extract_frozen(current_text).frontmatter
                    if base_fm and cur_fm:
                        base_dict = yaml.safe_load(base_fm) or {}
                        cur_dict = yaml.safe_load(cur_fm) or {}
                        for field in args.allow_frontmatter_field:
                            base_dict.pop(field, None)
                            cur_dict.pop(field, None)
                        if base_dict == cur_dict:
                            continue  # Only the allowed field changed — skip
                filtered.append(d)
            diffs = filtered

        all_diffs.extend(diffs)

    # Report
    if not all_diffs:
        print(f"✓ All frozen content preserved ({len(args.files)} file(s) checked).")
        return 0

    # Group by file
    by_file: dict[str, list[FrozenDiff]] = {}
    for d in all_diffs:
        by_file.setdefault(d.file, []).append(d)

    for file_name, file_diffs in sorted(by_file.items()):
        print(f"✗ {file_name}:")
        for d in file_diffs:
            print(f"    [{d.category}] {d.detail}")

    print(f"\nFAILED: {len(all_diffs)} frozen-content change(s) across {len(by_file)} file(s).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
