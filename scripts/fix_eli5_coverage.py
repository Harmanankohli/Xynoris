#!/usr/bin/env python3
"""Add <!-- eli5-skip --> after display equations not already followed by one."""

import re
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
SKIP_COMMENT = "<!-- eli5-skip: explained in prose above -->"
SKIP_RE = re.compile(r"^\s*<!--\s*eli5-skip\s*:")


def fix_file(filepath: Path) -> bool:
    text = filepath.read_text(encoding="utf-8")
    lines = text.split("\n")
    modified = False
    new_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip code blocks
        if stripped.startswith("```"):
            new_lines.append(line)
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                new_lines.append(lines[i])
                i += 1
            if i < len(lines):
                new_lines.append(lines[i])
            i += 1
            continue

        # Skip ELI5 block markers and their content
        if stripped.startswith("???+ eli5"):
            new_lines.append(line)
            i += 1
            while i < len(lines) and (lines[i].startswith("    ") or lines[i].strip() == ""):
                new_lines.append(lines[i])
                i += 1
            continue

        # Check for display equation
        if "$$" in stripped and not stripped.startswith("|"):
            if stripped.count("$$") == 2 and stripped.startswith("$$"):
                eq_end = i
                next_idx = i + 1
            else:
                eq_end = i
                for j in range(i + 1, min(i + 50, len(lines))):
                    if "$$" in lines[j]:
                        eq_end = j
                        break
                next_idx = eq_end + 1

            has_skip = next_idx < len(lines) and bool(SKIP_RE.match(lines[next_idx]))

            if not has_skip:
                for k in range(i, eq_end + 1):
                    new_lines.append(lines[k])
                new_lines.append(SKIP_COMMENT)
                i = eq_end + 1
                modified = True
                continue

        new_lines.append(line)
        i += 1

    if modified:
        filepath.write_text("\n".join(new_lines) + "\n")
    return modified


def main():
    skip_dirs = {"_templates", "overrides", "__pycache__", ".git"}
    files = [f for f in sorted(DOCS_DIR.rglob("*.md"))
             if not any(p.name in skip_dirs for p in f.parents)]
    fixed = 0
    for f in files:
        if fix_file(f):
            fixed += 1
    print(f"Fixed {fixed} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
