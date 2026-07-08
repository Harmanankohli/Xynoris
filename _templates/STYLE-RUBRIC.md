# Style Rewrite — Rubric

Check every item against the **rewritten** article. All items must be ✅ for the batch to pass.

| # | Check | Pass Condition |
|---|-------|----------------|
| 1 | **No passive voice in TL;DR** | Every sentence in the TL;DR has an explicit subject performing the action. Search for `is/are/was/were` + past participle. |
| 2 | **Every `$$` block has a plain-English sentence immediately before it** | The sentence before each display equation explains what the equation says, in words. No equation begins a subsection. |
| 3 | **Every `$$` block has a plain-English sentence immediately after it** | The sentence after states what the equation means operationally. "In plain terms:" is allowed but not required. |
| 4 | **All equations byte-identical to original** | Run `python scripts/check_frozen_content.py --base main <file>` — must exit 0 for the article. |
| 5 | **All code blocks byte-identical to original** | Same check as #4 covers fenced code blocks. |
| 6 | **No banned boilerplate phrases** | Search for every phrase in STYLE.md's "Banned Boilerplate Phrases" list (the source of truth). Zero occurrences in prose (frozen content classes exempt). |
| 7 | **At least one explicit trade-off framing** | Look for a `**X vs. Y**` or `**Trade-off:**` pattern where the article compares alternatives, presents both sides, and weighs in. |
| 8 | **TL;DR ≤ 6 sentences** | Count sentence boundaries in the TL;DR section. Must be 6 or fewer. |
| 9 | **All body-headings (#, ##, ###) identical to original** | Compare with the original file. Headings at every level are frozen — anchors are generated from all of them, and rewording breaks deep links. (Deliberately stricter than the plan's `##`-level minimum.) |
| 10 | **No unexplained acronyms** | Every acronym has its expansion at first use in the article: `retrieval-augmented generation (RAG)` not `RAG` without definition. |
| 11 | **At least one substantive analogy** | Look for `like`, `as`, `equivalent to`, or `think of` introducing a comparison whose parts map one-to-one onto the mechanism (STYLE.md Rule 6) — not a decorative name-drop. |
| 12 | **Word count within ±25% of original** | Compare body word counts (excluding frontmatter, code blocks, Mermaid). |
| 13 | **Frontmatter `last_reviewed` updated to current month** | `last_reviewed: YYYY-MM` matches the current calendar month. |
| 14 | **No passive voice chains** | A sentence with `is/are/was/were` + past participle is allowed (rarely), but two consecutive such sentences are not. |
| 15 | **Equation-framing phrasing varies** | Count display equations and occurrences of the literal string `In plain terms:`. The literal must appear on at most 50% of the article's `$$` blocks (STYLE.md Rule 11 lists alternatives). Trivially ✅ for articles with fewer than 2 display equations. |
| 16 | **Worked numeric example present, no new LaTeX** | For articles with 3+ display equations: at least one worked numeric example (real numbers, in plain text or code spans — never new `$…$` spans) follows a load-bearing equation (STYLE.md Rules 13–14). Trivially ✅ for articles with fewer than 3 display equations. |
| 17 | **Every `$$` block covered by ELI5 or skip** | Every display equation in the article is followed by a `???+ eli5` block **or** has a reasoned `<!-- eli5-skip: … -->` comment on the line after its closing `$$`. Clusters: one ELI5 block may cover up to 3 consecutive related equations in the same subsection. |
| 18 | **No LaTeX, symbols, or jargon in ELI5 blocks** | Every ELI5 block contains zero `$…$` spans, zero backslash commands, zero Greek letters, zero variable names, and no jargon terms (e.g., "vector," "probability," "log"). Search each block for `$`, `\`, and known jargon. |
| 19 | **ELI5 block length ≤ 12 sentences / 250 words** | Every ELI5 block has at most 12 sentences and at most 250 words. Count sentences by splitting on `[.!?]`; count words by splitting on whitespace. |
| 20 | **No repeated analogy families on the same page** | No two ELI5 blocks on the same page reuse the same analogy family (e.g., hills, cookies, sorting socks). Scan all blocks on the page and flag any family that appears twice. |

---

## How to Report

Add a table to the PR description:

```
## Style Rubric — batch-01

| File | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| memory-architectures.md | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| bayesian-inference.md | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
```

All cells must be ✅ for the batch to be reviewable.
