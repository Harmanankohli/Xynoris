---
title: How to Use This Site
tags:
  - guide
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# How to Use This Site

Xynoris works best when you use it as a prep system, not as a wiki to browse randomly. The goal is to convert scattered knowledge into interview-ready output: clear explanations, correct code, defensible system designs, and concise project stories.

## Who This Site Is For

This site is built for software engineers, ML practitioners, researchers, and AI engineers preparing for roles that combine modeling judgment with production engineering. It is useful if you are:

- Pivoting from software engineering into ML or GenAI.
- Preparing for MLE, applied scientist, research engineer, AI engineer, or ML platform interviews.
- Filling gaps between theory, coding, system design, and behavioral execution.
- Converting project experience into stronger interview stories.

The material assumes Python comfort and basic math maturity. If you are new to ML, start with a timeline-based study plan before jumping into company-specific pages.

## The Core Loop

Use this loop for every major topic:

1. **Preview the interview bar.** Read the TL;DR, self-assessment questions, and common mistakes first.
2. **Study the concept.** Focus on the assumptions, objective function, failure modes, and production implications.
3. **Recall without notes.** Explain it aloud, derive the key equation, or write the core algorithm from memory.
4. **Test under friction.** Do the quiz, implement the exercise, or answer the design prompt with a timer.
5. **Patch the gap.** Revisit only the part you missed, then repeat the test later.

The mistake to avoid is passive completion. A checked box only matters if you can reproduce the idea under interview pressure.

## How to Navigate

Most pages follow the same pattern: intuition first, then formalism, then interview prompts or checks. Equations often include a collapsible **"Explain Like I'm 5"** box after the display math. Use it when the symbols are blocking the idea; skip it when you already understand the derivation.

### Sidebar

The sidebar on the left organizes all content into sections: Concepts, Study Plans, Quizzes, Flashcards, Case Studies, Behavioral, and Company Guides. Each section expands to show individual topics. Click any item to jump directly to that page.

### Search

Use the search bar when you know the concept but not the page location. Search indexes titles, page bodies, and tags. Typing "transformer" surfaces attention, transformer architectures, KV-cache, decoding, and related GenAI pages.

**Search Tips:**

* Use specific terms: "BERT fine-tuning" instead of "transformers"
* Search by company: "google interview" or "#google"
* Search by difficulty: "beginner gradient descent"
* Use quotes for exact phrases: `"self-attention mechanism"`

**Keyboard Shortcuts:**

* `/` or `S` — Focus search bar
* `Esc` — Close search
* `↑` `↓` — Navigate results
* `Enter` — Open selected result

### Tags

Every page includes tags at the bottom (e.g., `#deep-learning`, `#system-design`, `#google`). Click any tag to see all related content. This is useful when you want to study a specific domain across multiple content types — for example, viewing all transformer-related concepts, quizzes, and case studies together.

## How to Study Effectively

### Active Recall

Passive reading creates the illusion of knowledge. Close the page and try to explain the concept aloud or write it from memory. Then compare against the page and correct only what you missed.

**Example Study Session:**

1. Read the attention mechanism page for 15 minutes.
2. Close the page and explain queries, keys, values, scaling, masking, and multi-head attention from memory.
3. Reopen the page and mark what you missed.
4. Implement scaled dot-product attention or answer the quiz.
5. Review the same idea tomorrow without looking first.

### Spaced Repetition

Review material at increasing intervals. After learning a concept, revisit it the next day, then three days later, then a week later. Prioritize due reviews over new topics when the same concept keeps slipping.

### Interleaving

Do not study one topic for hours in isolation. Mix related concepts in a single session: precision vs. recall with PR-AUC, regularization with bias-variance, RAG retrieval with evaluation. This forces you to distinguish similar tools, which is exactly what interviews test.

### Output Practice

Every week should include at least one artifact that looks like interview output:

- A timed coding solution with clean edge-case handling.
- A 45-minute ML system design walkthrough.
- A written error analysis for a failed model.
- A two-minute behavioral story with quantified impact.
- A one-page project explanation that links data, modeling, evaluation, and deployment.

## Using the Study Plans

Study plans provide a sequenced path through the material. Pick the smallest plan that matches your constraints:

| Constraint | Recommended Plan |
|------------|------------------|
| Less than 5 weeks | [4-Week Plan](study-plans/4-week-plan.md) |
| 6-10 weeks | [8-Week Plan](study-plans/8-week-plan.md) |
| 10+ weeks or weak fundamentals | [12-Week Plan](study-plans/12-week-plan.md) |
| Specific target role | [Role-Based Tracks](study-plans/role-based-tracks.md) |
| Specific company loop | [Company Guides](company-guides/index.md) |

Once you choose a plan:

1. Go to the **Study Plans** section in the sidebar.
2. Work through topics in order unless you have a clear reason to skip.
3. Mark topics complete only after you can answer the associated self-checks.
4. Reserve time each week for coding, system design, and behavioral practice.
5. Rebalance based on mock results, not comfort.

If you already know a topic well, test out of it. Do not reread familiar material just because it appears next in the plan.

## Testing Yourself

### Quizzes

Quizzes are most useful after recall, not during reading. After studying a topic:

1. Navigate to the **Quizzes** section.
2. Filter by topic or difficulty.
3. Attempt each question before revealing the answer.
4. Mark whether you got it right or wrong.
5. Write down the reason for each miss: concept gap, wording trap, math error, or rushed judgment.

Quiz questions range from definitional ("What is the bias-variance tradeoff?") to applied ("How would you handle class imbalance in a fraud detection model?"). The applied questions mirror actual interview prompts.

### Flashcards

Flashcards are optimized for rapid recall practice. Use them in short sessions of 10-15 minutes:

1. Go to **Flashcards** in the sidebar.
2. Select a deck or create a custom set from tagged content.
3. For each card, attempt to answer before flipping.
4. Rate your confidence — this adjusts review frequency.

Flashcards are most effective as a warmup before deeper study. They are not a substitute for coding, derivations, or system design practice.

## Tracking Progress

The progress tracker gives you a dashboard view of preparation status. Treat it as a diagnostic, not a score. It shows:

- **Completion percentage** per section and overall.
- **Items due for review** based on spaced repetition intervals.
- **Weak areas** where your quiz accuracy is lowest.
- **Time invested** per topic and total.

Check progress weekly. If a section shows low completion or poor quiz scores, schedule review time before adding new topics.

## Practice System Design

Case studies present end-to-end ML system design scenarios. To use them effectively:

1. Read the problem statement. Don't look at the solution yet.
2. Spend 20-30 minutes sketching your design before reading the solution.
3. Cover requirements, metrics, data, features, model choices, training, serving, evaluation, monitoring, and iteration.
4. Compare your design to the reference solution.
5. Note gaps — these are your study priorities.

Practice verbalizing your design. System design interviews reward prioritization and communication as much as technical correctness. Time yourself to build comfort with the 45-minute constraint.

## Preparing for Behavioral

Technical skills get you in the door. Behavioral performance often determines the final decision. The behavioral section provides:

- Common interview questions organized by category (leadership, conflict, failure, impact).
- STAR method templates for structuring responses.
- Example answers from real interview experiences.

To prepare:

1. Identify 5-8 stories from your experience that demonstrate impact, leadership, collaboration, and learning from failure.
2. Write each story using the STAR format: Situation, Task, Action, Result.
3. Practice telling each story in 2-3 minutes.
4. Map each story to multiple question types — one strong story can answer several different behavioral questions.

## Company-Specific Prep

Company guides provide targeted preparation for specific organizations:

- **Interview format** — number of rounds, types of questions, typical duration.
- **Technical focus areas** — what each company emphasizes (e.g., coding depth vs. ML theory vs. system design).
- **Culture and values** — what behavioral traits each company prioritizes.
- **Preparation checklist** — where to spend the next week for that company.

Start with target companies, but do not overfit too early. Company guides are most useful after your fundamentals are stable.

## Contributing

This site improves through community contributions. To add content:

1. Fork the repository.
2. Add your content in the appropriate directory (concepts, quizzes, case-studies, etc.).
3. Follow the existing format — each file uses frontmatter for metadata (title, tags, difficulty, author).
4. Submit a pull request with a clear description of what you're adding and why.

Content guidelines:

- Be precise. Interview prep material must be accurate.
- Be practical. Explain concepts in terms of how they appear in interviews, not just how they appear in textbooks.
- Be concise. Respect the reader's preparation time.

If you find errors in existing content, open an issue or submit a fix. Accuracy is a shared responsibility.

## Mobile & Responsive Usage

Xynoris is fully optimized for mobile study:

* **Navigation**: Tap the menu icon (☰) to access the sidebar on mobile
* **Math Rendering**: Equations are responsive and scrollable on small screens
* **Code Blocks**: Swipe horizontally to view long code lines
* **Offline Access**: Enable your browser's offline mode to cache content for commute studying
* **Dark Mode**: Automatically adapts to your system preferences

!!! tip "Mobile Study Tips"
    * Use portrait mode for reading concepts, landscape for code examples
    * Pin frequently-used pages as browser bookmarks
    * Use the "ELI5" math explanations (🧸 icon) for quick review on mobile

## Troubleshooting

### Common Issues

**Math equations not rendering?**

* Wait a few seconds for MathJax to load
* Refresh the page if equations show as LaTeX code
* Clear browser cache if issues persist

**Search not working?**

* Ensure JavaScript is enabled
* Try closing and reopening the search with `/` key
* Check your browser console for errors

**Progress not saving?**

* Progress is stored in browser localStorage
* Don't use incognito/private browsing mode
* Check that cookies/storage aren't blocked
* Use the same browser consistently

**Links broken or pages not loading?**

* Check your internet connection
* Try a hard refresh (Ctrl+Shift+R or Cmd+Shift+R)
* Report persistent broken links via GitHub issues

**Quiz answers not revealing?**

* Click the expandable sections ("???") to reveal answers
* Ensure JavaScript is enabled
* Try refreshing the page

---

Start with a study plan, test yourself daily, track progress weekly, and practice system design under time constraints. The standard is not whether a page feels familiar; it is whether you can produce a strong answer when the clock is running.
