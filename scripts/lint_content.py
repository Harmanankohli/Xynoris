#!/usr/bin/env python3
"""
Content quality linter for the EpochZero MkDocs site.

Checks:
  1. Frontmatter: every .md file under docs/ must have YAML frontmatter
     with at least `title` and `tags` fields.
  2. Internal links: relative markdown links must resolve to an existing file.
  3. Code blocks: fenced code blocks (```) must specify a language.
  4. Content length: pages must contain >100 words of body content
     (excluding frontmatter).

Exit code 0 = all checks pass, 1 = at least one failure.
"""

from __future__ import annotations

import os
import re
import sys
import yaml
from pathlib import Path
from typing import NamedTuple

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
MIN_WORDS = 100

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

class Issue(NamedTuple):
    file: str
    check: str
    message: str


def collect_markdown_files(root: Path) -> list[Path]:
    """Return every .md file under *root*, skipping templates/overrides."""
    skip_dirs = {"_templates", "overrides", "__pycache__", ".git"}
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for f in filenames:
            if f.endswith(".md"):
                files.append(Path(dirpath) / f)
    return sorted(files)


def parse_frontmatter(text: str) -> tuple[dict | None, str]:
    """Return (frontmatter_dict, body_after_frontmatter).

    Returns (None, full_text) when no frontmatter block is present.
    """
    if not text.startswith("---"):
        return None, text
    # Find the closing ---
    end = text.find("---", 3)
    if end == -1:
        return None, text
    raw = text[3:end]
    body = text[end + 3:].lstrip("\n")
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError:
        return None, text
    if not isinstance(data, dict):
        return None, text
    return data, body


def word_count(text: str) -> int:
    """Approximate word count, ignoring markdown syntax artifacts."""
    # Strip code blocks entirely (they inflate word count without real prose)
    cleaned = re.sub(r"```[\s\S]*?```", "", text)
    # Strip inline code
    cleaned = re.sub(r"`[^`]+`", "", cleaned)
    # Strip markdown link syntax but keep the display text
    cleaned = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cleaned)
    # Strip image syntax
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]*\)", "", cleaned)
    # Strip HTML tags
    cleaned = re.sub(r"</?[a-zA-Z][^>]*>", "", cleaned)
    # Strip admonition markers and other special lines
    cleaned = re.sub(r"^!!!.*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^---+$", "", cleaned, flags=re.MULTILINE)
    words = cleaned.split()
    return len(words)


# Matches fenced code blocks: ``` at line start, optional language tag
_FENCE_RE = re.compile(r"^(`{3,})(.*)", re.MULTILINE)

# Matches internal markdown links: [text](target) but not ![img](target)
_LINK_RE = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)]+)\)")


# ──────────────────────────────────────────────
# Checks
# ──────────────────────────────────────────────

def check_frontmatter(filepath: Path, text: str) -> list[Issue]:
    """Verify frontmatter exists with required fields."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)
    fm, _ = parse_frontmatter(text)
    if fm is None:
        issues.append(Issue(str(rel), "frontmatter", "Missing YAML frontmatter block"))
        return issues
    for field in ("title", "tags"):
        if field not in fm or fm[field] is None:
            issues.append(Issue(str(rel), "frontmatter", f"Missing required field: {field}"))
    return issues


def check_internal_links(filepath: Path, text: str) -> list[Issue]:
    """Check that every relative markdown link resolves to an existing file."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)

    stripped = re.sub(r"```[\s\S]*?```", "", text)
    for match in _LINK_RE.finditer(stripped):
        target = match.group(2).strip()

        # Skip external links, anchors, mailto, and special schemes
        if re.match(r"^(https?://|mailto:|#|tel:)", target):
            continue

        # Strip anchor fragment for file-existence check
        target_path = target.split("#")[0]
        if not target_path:
            # Pure anchor link (#section) — skip
            continue

        # Resolve relative to the directory containing this file
        resolved = (filepath.parent / target_path).resolve()

        # MkDocs converts .md → .html, so links might omit the extension
        # or point to a directory index.  Try several candidates.
        candidates = [
            resolved,
            resolved.with_suffix(".md") if resolved.suffix == "" else resolved,
        ]
        # Also handle the case where the link already ends in .md
        if not any(c.exists() for c in candidates):
            # Try as directory with index.md
            dir_candidate = resolved / "index.md"
            candidates.append(dir_candidate)
            if not any(c.exists() for c in candidates):
                issues.append(
                    Issue(str(rel), "link", f"Broken internal link: [{match.group(1)}]({target})")
                )

    return issues


def check_code_blocks(filepath: Path, text: str) -> list[Issue]:
    """Ensure every fenced code block specifies a language."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)

    in_fence = False
    open_backtick_count = 0
    for match in _FENCE_RE.finditer(text):
        backtick_count = len(match.group(1))
        if in_fence:
            if backtick_count >= open_backtick_count:
                in_fence = False
            continue
        lang = match.group(2).strip()
        if not lang:
            line_num = text[: match.start()].count("\n") + 1
            issues.append(
                Issue(str(rel), "code-block", f"Code block at line {line_num} has no language tag")
            )
        in_fence = True
        open_backtick_count = backtick_count

    return issues


_SKIP_CONTENT_LENGTH = {"tags.md", "404.md"}


def check_content_length(filepath: Path, text: str) -> list[Issue]:
    """Verify the page has more than MIN_WORDS words of body content."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)
    if rel.name in _SKIP_CONTENT_LENGTH:
        return issues
    _, body = parse_frontmatter(text)
    wc = word_count(body)
    if wc < MIN_WORDS:
        issues.append(
            Issue(str(rel), "content-length", f"Page has only {wc} words (minimum {MIN_WORDS})")
        )
    return issues


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> int:
    if not DOCS_DIR.is_dir():
        print(f"ERROR: docs directory not found at {DOCS_DIR}", file=sys.stderr)
        return 1

    files = collect_markdown_files(DOCS_DIR)
    all_issues: list[Issue] = []

    checks = [
        ("frontmatter", check_frontmatter),
        ("link", check_internal_links),
        ("code-block", check_code_blocks),
        ("content-length", check_content_length),
    ]

    for filepath in files:
        text = filepath.read_text(encoding="utf-8")
        for _check_name, check_fn in checks:
            all_issues.extend(check_fn(filepath, text))

    # ── Report ──────────────────────────────────
    by_check: dict[str, list[Issue]] = {}
    for issue in all_issues:
        by_check.setdefault(issue.check, []).append(issue)

    for check_name in ("frontmatter", "link", "code-block", "content-length"):
        issues = by_check.get(check_name, [])
        if not issues:
            print(f"  ✓ {check_name}: all clear ({len(files)} files checked)")
        else:
            print(f"  ✗ {check_name}: {len(issues)} issue(s)")
            for issue in issues:
                print(f"      {issue.file}: {issue.message}")

    print()
    total = len(all_issues)
    if total == 0:
        print(f"All checks passed ({len(files)} files).")
        return 0
    else:
        print(f"FAILED: {total} issue(s) across {len(files)} files.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
