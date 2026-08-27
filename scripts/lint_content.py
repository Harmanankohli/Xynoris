#!/usr/bin/env python3
"""
Content quality linter for the Xynoris MkDocs site.

Checks:
  1. Frontmatter: every .md file under docs/ must have YAML frontmatter
     with at least `title` and `tags` fields.
  2. Internal links: relative markdown links must resolve to an existing file.
  3. Code blocks: fenced code blocks (```) must specify a language.
  4. Content length: pages must contain >100 words of body content
     (excluding frontmatter).

ELI5 checks run by default. Use --no-eli5 to skip them, or --eli5
with optional file paths to run ELI5 checks on a targeted subset.

With --style:
  5. Banned boilerplate phrases: no occurrences in body prose.
  6. TL;DR length: must not exceed 6 sentences.
  7. Display equation prose: every `$$` block must be preceded and followed
     by a prose line (not a heading or another `$$` block).

Exit code 0 = all checks pass, 1 = at least one lint failure,
2 = invalid command-line usage.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import yaml
from pathlib import Path
from typing import Any, NamedTuple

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


def parse_frontmatter_with_line_offset(text: str) -> tuple[dict | None, str, int]:
    """Return frontmatter, body, and the number of lines before body starts."""
    fm, body = parse_frontmatter(text)
    if fm is None:
        return fm, body, 0
    body_start = len(text) - len(body)
    return fm, body, text[:body_start].count("\n")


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
_FENCE_RE = re.compile(r"^[ \t]*(`{3,})(.*)", re.MULTILINE)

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


def _math_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) positions of $$...$$ and $...$ spans to be skipped."""
    spans = []
    for m in re.finditer(r"(?<!\$)\$\$(?!\$)[\s\S]*?(?<!\$)\$\$(?!\$)", text):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"(?<!\$)\$(?!\$)[^\n$]*?\$(?!\$)", text):
        spans.append((m.start(), m.end()))
    return spans


def check_internal_links(filepath: Path, text: str) -> list[Issue]:
    """Check that every relative markdown link resolves to an existing file."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)

    stripped = re.sub(r"```[\s\S]*?```", "", text)
    stripped = re.sub(r'data-code="(?:\\.|[^"\\])*"', "", stripped, flags=re.DOTALL)
    math_spans = _math_spans(stripped)
    for match in _LINK_RE.finditer(stripped):
        # Skip matches that fall inside math content
        if any(span[0] <= match.start() < span[1] for span in math_spans):
            continue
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
    _, body, line_offset = parse_frontmatter_with_line_offset(text)
    wc = word_count(body)
    if wc < MIN_WORDS:
        issues.append(
            Issue(str(rel), "content-length", f"Page has only {wc} words (minimum {MIN_WORDS})")
        )
    return issues


# ══════════════════════════════════════════════
# Style checks (opt-in via --style)
# ══════════════════════════════════════════════

_BANNED_PHRASES: list[tuple[str, str]] = [
    (r"\bIn this article we will\b", "Banned phrase: 'In this article we will'"),
    (r"\bIt is important to note that\b", "Banned phrase: 'It is important to note that'"),
    (r"\bIt should be noted\b", "Banned phrase: 'It should be noted'"),
    (r"\bIt is worth mentioning\b", "Banned phrase: 'It is worth mentioning'"),
    (r"\bNote that\b", "Banned phrase: 'Note that' (sentence opener)"),
    (r"\bdelve\b", "Banned phrase: 'delve'"),
    (r"\bin order to\b", "Banned phrase: 'in order to' (use 'to')"),
    (r"\bnot only\s+.+\bbut also\b", "Banned phrase: 'not only … but also'"),
]


def check_banned_phrases(filepath: Path, text: str) -> list[Issue]:
    """Check body prose for banned boilerplate phrases."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)

    _, body, line_offset = parse_frontmatter_with_line_offset(text)
    # Strip code blocks and mermaid blocks
    cleaned = re.sub(r"```[\s\S]*?```", "", body)
    cleaned = re.sub(r"```mermaid[\s\S]*?```", "", cleaned)

    for pattern, message in _BANNED_PHRASES:
        for match in re.finditer(pattern, cleaned, re.IGNORECASE):
            line_num = cleaned[: match.start()].count("\n") + 1 + line_offset
            issues.append(Issue(str(rel), "style-banned-phrase",
                                f"Line {line_num}: {message}"))
    return issues


def check_tldr_length(filepath: Path, text: str) -> list[Issue]:
    """Check that TL;DR section has at most 6 sentences."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)

    _, body = parse_frontmatter(text)
    # Strip code blocks
    cleaned = re.sub(r"```[\s\S]*?```", "", body)

    lines = cleaned.split("\n")
    for idx, line in enumerate(lines):
        heading_match = re.match(r"^([ \t]*)#{2,3}\s+TL;DR\s*$", line, re.IGNORECASE)
        if not heading_match:
            continue

        indent = heading_match.group(1)
        body_lines = []
        for candidate in lines[idx + 1:]:
            if re.match(rf"^{re.escape(indent)}#{{2,3}}\s+", candidate):
                break
            body_lines.append(candidate)

        tldr_text = "\n".join(body_lines).strip()
        if not tldr_text:
            continue

        sentences = re.split(r"(?<=[.!?])\s+", tldr_text)
        sentences = [sentence.strip() for sentence in sentences if sentence.strip()]

        if len(sentences) > 6:
            issues.append(Issue(str(rel), "style-tldr-length",
                                f"TL;DR has {len(sentences)} sentences (max 6)"))

    return issues


_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


def check_equation_prose(filepath: Path, text: str) -> list[Issue]:
    """Check that every display equation has prose before and after it."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)

    _, body, line_offset = parse_frontmatter_with_line_offset(text)

    lines = body.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        # Look for display math opening
        if "$$" in line and not line.strip().startswith("```"):
            eq_start = i
            # Check for single-line equation: $$...$$ on one line
            stripped = line.strip()
            if stripped.count("$$") == 2 and stripped.startswith("$$"):
                eq_end = i  # Opening and closing on same line
            else:
                # Multi-line: find the closing $$
                for j in range(i + 1, min(i + 50, len(lines))):
                    if "$$" in lines[j]:
                        eq_end = j
                        break
                else:
                    i += 1
                    continue  # Malformed equation

            # Check preceding line (non-empty, non-heading, non-math)
            prev_line = ""
            for k in range(eq_start - 1, -1, -1):
                candidate = lines[k].strip()
                if candidate and not candidate.startswith("```"):
                    prev_line = candidate
                    break

            if not prev_line:
                issues.append(Issue(str(rel), "style-equation-prose",
                                    f"Line {eq_start + 1 + line_offset}: display equation has no preceding prose"))
            elif prev_line.startswith("#"):
                issues.append(Issue(str(rel), "style-equation-prose",
                                    f"Line {eq_start + 1 + line_offset}: display equation immediately follows heading (need prose in between)"))

            # Check following line (non-empty, non-heading, non-math)
            next_line = ""
            for k in range(eq_end + 1, len(lines)):
                candidate = lines[k].strip()
                if candidate and not candidate.startswith("```"):
                    next_line = candidate
                    break

            if not next_line:
                issues.append(Issue(str(rel), "style-equation-prose",
                                    f"Line {eq_start + 1 + line_offset}: display equation has no following prose"))
            elif next_line.startswith("#"):
                issues.append(Issue(str(rel), "style-equation-prose",
                                    f"Line {eq_start + 1 + line_offset}: display equation immediately followed by heading (need prose in between)"))
            elif next_line.startswith("$$"):
                issues.append(Issue(str(rel), "style-equation-prose",
                                    f"Line {eq_start + 1 + line_offset}: consecutive display equations without intervening prose"))

            # Skip to after this equation
            i = eq_end

        i += 1

    return issues


# ══════════════════════════════════════════════
# ELI5 checks (default; target with --eli5, disable with --no-eli5)
# ══════════════════════════════════════════════

# Regex for display math opening/closing lines
_DISPLAY_MATH_OPEN_RE = re.compile(r"^\s*\$\$")
_DISPLAY_MATH_CLOSE_RE = re.compile(r"\$\$\s*$")

# Regex for eli5 admonition marker
_ELI5_MARKER_RE = re.compile(r"^\s*\?\?\?\+\s+eli5\s+\"(.*)\"\s*$")
# Regex for eli5-skip HTML comment
_ELI5_SKIP_RE = re.compile(r"^\s*<!--\s*eli5-skip\s*:\s*(.*?)\s*-->\s*$")
# Regex for headings (## or ###)
_HEADING_RE = re.compile(r"^(#{2,3})\s+")
# Regex for LaTeX commands inside block content
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")


def _eli5_body_bounds(lines: list[str], marker_index: int) -> tuple[int, int]:
    """Return the body slice for an ELI5 admonition.

    ELI5 blocks can appear inside tabbed Markdown, where the marker is already
    indented. The body must be indented one level deeper than the marker.
    """
    marker_indent = len(lines[marker_index]) - len(lines[marker_index].lstrip(" "))
    body_prefix = " " * (marker_indent + 4)
    start = marker_index + 1
    end = start
    while end < len(lines) and (lines[end].startswith(body_prefix) or lines[end].strip() == ""):
        end += 1
    return start, end


def check_eli5(filepath: Path, text: str) -> list[Issue]:
    """Check ELI5 coverage and block format."""
    issues: list[Issue] = []
    rel = filepath.relative_to(DOCS_DIR)

    _, body, line_offset = parse_frontmatter_with_line_offset(text)
    lines = body.split("\n")

    # ── Phase 1: Find all equation positions, section boundaries,
    #    eli5 blocks, and skip comments ──────────────────────────

    # Each entry: (line_index, section_name)
    equations: list[tuple[int, str]] = []
    # Each entry: line_index where ???+ eli5 marker was found
    eli5_blocks: list[int] = []
    # Each entry: (line_index of closing $$, reason)
    skip_comments: list[tuple[int, str]] = []

    current_section = ""

    i = 0
    while i < len(lines):
        line = lines[i]

        # Track headings
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            current_section = line.strip()

        # Skip code blocks
        if line.strip().startswith("```"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                i += 1
            i += 1
            continue

        # Find display equations
        if _DISPLAY_MATH_OPEN_RE.search(line) and "$$" in line:
            stripped = line.strip()
            if stripped.count("$$") == 2 and stripped.startswith("$$"):
                # Single-line equation $$...$$
                eq_line = i
                # Check for eli5-skip on the next line
                if i + 1 < len(lines):
                    skip_match = _ELI5_SKIP_RE.match(lines[i + 1])
                    if skip_match:
                        reason = skip_match.group(1).strip()
                        skip_comments.append((eq_line, reason))
                        i += 1  # skip the comment line
                equations.append((eq_line, current_section))
            else:
                # Multi-line: find closing $$
                eq_line = i
                eq_close = i
                for j in range(i + 1, min(i + 50, len(lines))):
                    if "$$" in lines[j]:
                        eq_close = j
                        break
                # Check for eli5-skip after the closing $$
                if eq_close + 1 < len(lines):
                    skip_match = _ELI5_SKIP_RE.match(lines[eq_close + 1])
                    if skip_match:
                        reason = skip_match.group(1).strip()
                        skip_comments.append((eq_line, reason))
                        i = eq_close + 1  # skip the comment line
                equations.append((eq_line, current_section))
                i = eq_close
            i += 1
            continue

        # Find ELI5 markers
        eli5_match = _ELI5_MARKER_RE.match(line)
        if eli5_match:
            eli5_blocks.append(i)
            # Validate title
            title = eli5_match.group(1).strip()
            if title != "\U0001f9f8 Explain Like I'm 5":
                    issues.append(Issue(str(rel), "eli5",
                                        f"Line {i + 1 + line_offset}: ELI5 block has wrong title: '{title}' "
                                        f"(expected '\"\\U0001f9f8 Explain Like I\\'m 5\"')"))

            # Check body: must have 4-space-indented content
            body_start, body_end = _eli5_body_bounds(lines, i)
            block_body_lines = lines[body_start:body_end]

            if not block_body_lines or all(line.strip() == "" for line in block_body_lines):
                issues.append(Issue(str(rel), "eli5",
                                    f"Line {i + 1 + line_offset}: ELI5 block has no indented body content"))
            else:
                body_text = "\n".join(line for line in block_body_lines if line.strip())
                # Check for math/jargon in body
                body_clean = "\n".join(block_body_lines)
                if "$" in body_clean:
                    issues.append(Issue(str(rel), "eli5",
                                        f"Line {i + 1 + line_offset}: ELI5 block contains '$' (math notation not allowed)"))
                if r"\\(" in body_clean:
                    issues.append(Issue(str(rel), "eli5",
                                        f"Line {i + 1 + line_offset}: ELI5 block contains '\\(' (inline math not allowed)"))
                if _LATEX_CMD_RE.search(body_clean):
                    issues.append(Issue(str(rel), "eli5",
                                        f"Line {i + 1 + line_offset}: ELI5 block contains backslash-LaTeX commands"))

                # Count words
                wc = len(body_text.split())
                if wc > 250:
                    issues.append(Issue(str(rel), "eli5",
                                        f"Line {i + 1 + line_offset}: ELI5 block has {wc} words (max 250)"))

                # Count sentences
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_text) if s.strip()]
                if len(sentences) > 12:
                    issues.append(Issue(str(rel), "eli5",
                                        f"Line {i + 1 + line_offset}: ELI5 block has {len(sentences)} sentences (max 12)"))

            i = body_end
            continue

        i += 1

    # ── Phase 2: Validate skip comments have non-empty reason ──
    for eq_line, reason in skip_comments:
        if not reason:
            issues.append(Issue(str(rel), "eli5",
                                f"Line {eq_line + 1 + line_offset}: eli5-skip comment has empty reason"))

    # ── Phase 3: Check coverage ─────────────────────────────────
    # Walk through sections. Within the current section, track uncovered equations
    # and match them to ELI5 blocks or skip comments.

    # Build a map: eq_index -> whether it's covered by a skip comment
    eq_has_skip = {eq_line: False for (eq_line, _) in equations}
    for eq_line, _ in skip_comments:
        eq_has_skip[eq_line] = True

    # For coverage, we need to match ELI5 blocks to equations within the same section
    # Build a list of all "events" sorted by line: equations, eli5 blocks, section changes
    class Event:
        def __init__(self, line: int, kind: str, section: str, data=None):
            self.line = line
            self.kind = kind  # "eq", "eli5", "section"
            self.section = section
            self.data = data

    events: list[Event] = []
    for eq_line, section in equations:
        events.append(Event(eq_line, "eq", section))
    for eli5_line in eli5_blocks:
        events.append(Event(eli5_line, "eli5", ""))
    events.sort(key=lambda e: e.line)

    # Track uncovered equations in the current section
    uncovered_eqs: list[int] = []  # line numbers of uncovered equations
    for event in events:
        if event.kind == "eq":
            eq_line = event.line
            if not eq_has_skip.get(eq_line, False):
                uncovered_eqs.append(eq_line)

        if event.kind == "eli5":
            # This ELI5 block covers up to 3 most recent uncovered equations
            if len(uncovered_eqs) > 3:
                # Only the 3 most recent are covered by this block
                for eq_line in uncovered_eqs[:-3]:
                    issues.append(Issue(str(rel), "eli5",
                                        f"Line {eq_line + 1 + line_offset}: display equation not covered by any ELI5 block "
                                        f"or eli5-skip comment"))
                uncovered_eqs = uncovered_eqs[-3:]
            # Clear covered equations
            uncovered_eqs = []

    # Any remaining uncovered equations
    for eq_line in uncovered_eqs:
        issues.append(Issue(str(rel), "eli5",
                            f"Line {eq_line + 1 + line_offset}: display equation not covered by any ELI5 block "
                            f"or eli5-skip comment"))

    return issues


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> int:
    if not DOCS_DIR.is_dir():
        print(f"ERROR: docs directory not found at {DOCS_DIR}", file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser(description="Xynoris content linter.")
    parser.add_argument("--style", action="store_true",
                        help="Run style checks (banned phrases, TL;DR length, equation prose)")
    parser.add_argument("--eli5", nargs="*", default=None,
                        help="Run ELI5 checks on specified docs/ files (or all files if none given)")
    parser.add_argument("--no-eli5", action="store_true",
                        help="Skip ELI5 checks (opt out)")
    args, _ = parser.parse_known_args()

    if args.eli5 is not None:
        # Specific files or all files
        if args.eli5:
            files = []
            for raw_path in args.eli5:
                filepath = Path(raw_path).resolve()
                if not filepath.exists():
                    parser.error(f"--eli5 path does not exist: {raw_path}")
                if filepath.suffix != ".md":
                    parser.error(f"--eli5 path is not a Markdown file: {raw_path}")
                try:
                    filepath.relative_to(DOCS_DIR)
                except ValueError:
                    parser.error(f"--eli5 path must be inside docs/: {raw_path}")
                files.append(filepath)
        else:
            files = collect_markdown_files(DOCS_DIR)
    else:
        files = collect_markdown_files(DOCS_DIR)

    all_issues: list[Issue] = []

    active_checks: list[tuple[str, Any]] = [
        ("frontmatter", check_frontmatter),
        ("link", check_internal_links),
        ("code-block", check_code_blocks),
        ("content-length", check_content_length),
    ]

    if args.style:
        active_checks += [
            ("style-banned-phrase", check_banned_phrases),
            ("style-tldr-length", check_tldr_length),
            ("style-equation-prose", check_equation_prose),
        ]

    if not args.no_eli5:
        active_checks.append(("eli5", check_eli5))

    for filepath in files:
        text = filepath.read_text(encoding="utf-8")
        for _check_name, check_fn in active_checks:
            all_issues.extend(check_fn(filepath, text))

    # ── Report ──────────────────────────────────
    by_check: dict[str, list[Issue]] = {}
    for issue in all_issues:
        by_check.setdefault(issue.check, []).append(issue)

    for check_name, _ in active_checks:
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
