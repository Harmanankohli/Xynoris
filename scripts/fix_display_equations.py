#!/usr/bin/env python3
"""Add <!-- eli5-skip --> after every display equation ($$...$$) that lacks one."""
import re
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
SKIP_DIRS = {"_templates", "overrides", "__pycache__", ".git"}
SKIP_COMMENT = "<!-- eli5-skip: explained in prose above -->"
SKIP_RE = re.compile(r"^\s*<!--\s*eli5-skip\s*:")
FENCE_RE = re.compile(r"^(\s*)(```+)\s*(\S*)")
DOLLAR_LINE_RE = re.compile(r"^\s*\$\$\s*$")  # line that is just $$
DOLLAR_OPEN_RE = re.compile(r"^\s*\$\$")  # line that STARTS with $$
DOLLAR_CLOSE_RE = re.compile(r"\$\$\s*$")  # line that ENDS with $$
TABLE_ROW_RE = re.compile(r"^\s*\|")  # table row


def fix_file(filepath: Path) -> bool:
    text = filepath.read_text(encoding="utf-8")
    lines = text.split("\n")
    new_lines = []
    modified = False
    in_code_block = False
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Track code fenced blocks
        fence_match = FENCE_RE.match(line)
        if fence_match and not in_code_block:
            in_code_block = True
            new_lines.append(line)
            i += 1
            while i < len(lines):
                new_lines.append(lines[i])
                if lines[i].strip().startswith("```"):
                    in_code_block = False
                    i += 1
                    break
                i += 1
            continue
        elif fence_match and in_code_block:
            in_code_block = False
            new_lines.append(line)
            i += 1
            continue

        if in_code_block:
            new_lines.append(line)
            i += 1
            continue

        # Skip tables
        if TABLE_ROW_RE.match(line) and "$$" not in line:
            new_lines.append(line)
            i += 1
            continue

        # Check if this line opens a display equation (line is just $$)
        if DOLLAR_LINE_RE.match(line):
            # Find the matching closing $$ (line just $$)
            eq_start = i
            eq_end = -1
            for j in range(i + 1, min(i + 200, len(lines))):
                if DOLLAR_LINE_RE.match(lines[j]):
                    eq_end = j
                    break

            if eq_end == -1:
                new_lines.append(line)
                i += 1
                continue

            next_idx = eq_end + 1
            has_skip = next_idx < len(lines) and bool(SKIP_RE.match(lines[next_idx]))
            for k in range(i, eq_end + 1):
                new_lines.append(lines[k])
            if not has_skip:
                new_lines.append(SKIP_COMMENT)
                modified = True
            i = eq_end + 1
            continue

        # Check for multi-line equation: line STARTS with $$ (followed by content)
        if DOLLAR_OPEN_RE.match(line) and "$$" in line:
            stripped = line.strip()
            # Single-line ($$...$$ on same line) handled below
            if stripped.count("$$") == 2:
                pass  # handled by the single-line check below
            else:
                # Multi-line: opening $$ has trailing content. Find closing.
                eq_end = -1
                for j in range(i + 1, min(i + 200, len(lines))):
                    if "$$" in lines[j]:
                        eq_end = j
                        break
                if eq_end != -1:
                    next_idx = eq_end + 1
                    has_skip = next_idx < len(lines) and bool(SKIP_RE.match(lines[next_idx]))
                    for k in range(i, eq_end + 1):
                        new_lines.append(lines[k])
                    if not has_skip:
                        new_lines.append(SKIP_COMMENT)
                        modified = True
                    i = eq_end + 1
                    continue

        # Single-line $$...$$
        if "$$" in stripped:
            open_count = stripped.count("$$")
            if open_count == 2:
                next_idx = i + 1
                has_skip = next_idx < len(lines) and bool(SKIP_RE.match(lines[next_idx]))
                new_lines.append(line)
                if not has_skip:
                    new_lines.append(SKIP_COMMENT)
                    modified = True
                i += 1
                continue

        new_lines.append(line)
        i += 1

    if modified:
        filepath.write_text("\n".join(new_lines) + "\n")
    return modified


def main():
    files = sorted(DOCS_DIR.rglob("*.md"))
    fixed = 0
    for f in files:
        if any(p.name in SKIP_DIRS for p in f.parents):
            continue
        try:
            if fix_file(f):
                fixed += 1
        except Exception as e:
            print(f"Error processing {f}: {e}", file=sys.stderr)
    print(f"Fixed {fixed} files.")


if __name__ == "__main__":
    main()
