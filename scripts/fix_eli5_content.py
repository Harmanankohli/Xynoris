#!/usr/bin/env python3
"""Batch-fix ELI5 block content: remove $ and \ from inside ELI5 blocks."""

import re
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
SKIP_DIRS = {"_templates", "overrides", "__pycache__", ".git"}

_ELI5_MARKER_RE = re.compile(r'^\s*\?\?\?\+\s+eli5')


def fix_file(filepath: Path) -> bool:
    text = filepath.read_text(encoding="utf-8")
    lines = text.split("\n")
    new_lines = list(lines)
    modified = False

    i = 0
    while i < len(new_lines):
        line = new_lines[i]
        if _ELI5_MARKER_RE.match(line):
            block_start = i + 1
            block_lines = []
            k = block_start
            while k < len(new_lines) and (new_lines[k].startswith("    ") or new_lines[k].strip() == ""):
                block_lines.append(k)
                k += 1
            block_end = k

            # Process each line in the block
            for li in block_lines:
                old = new_lines[li]
                # Remove $...$ inline math (replace $text$ with just text)
                new_line = re.sub(r'\$(.+?)\$', r'\1', old)
                # Remove backslash from LaTeX commands: \command -> command
                new_line = re.sub(r'\\([a-zA-Z{}])', r'\1', new_line)
                # Remove standalone braces used for grouping: { and }
                # But be careful not to remove valid punctuation
                new_line = re.sub(r'\{([^}]+)\}', r'\1', new_line)
                if new_line != old:
                    new_lines[li] = new_line
                    modified = True

            i = block_end
        else:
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
        if fix_file(f):
            fixed += 1
    print(f"Fixed {fixed} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
