---
title: "Practice Platforms"
tags:
  - resources
  - practice
  - "difficulty: beginner"
last_reviewed: 2026-07
---
## Platform Categories

```mermaid
flowchart LR
    ROOT["Practice Platforms"]

    subgraph SG0["Coding"]
        N0_0["LeetCode"]
        N0_1["HackerRank"]
        N0_2["CodeSignal"]
    end

    subgraph SG1["ML Design"]
        N1_0["ML System Design"]
        N1_1["Interview Query"]
        N1_2["PrepVector"]
    end

    subgraph SG2["Mock Interviews"]
        N2_0["Pramp"]
        N2_1["Interviewing.io"]
        N2_2["MeetAPro"]
    end

    subgraph SG3["AI Practice"]
        N3_0["Agora"]
        N3_1["Shortcut"]
        N3_2["Build Space"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

# Practice Platforms

Where to practice coding, ML problems, and system design — and how to actually use each platform effectively. A platform is only useful if you use it with a strategy.

**The key principle:** Deliberate practice beats volume. Solving 50 problems with reflection and pattern recognition beats solving 200 problems mindlessly. After each problem, ask: "What pattern did this use? When would I see this again?"

???+ eli5 "🧸 Explain Like I'm 5"
    Interview preparation requires deliberate practice on the right platforms. LeetCode for coding, custom ML problem sites for ML design, and mock interview tools for communication. The mistake most candidates make is treating practice as a numbers game — quantity over quality. This page tells you which platform to use for which skill, and more importantly, how to actually practice on each one instead of just grinding.

---

## Coding Practice

### 1. LeetCode
**URL:** leetcode.com
**Cost:** Free tier available; Premium ($35/month or $159/year) for company-tagged problems and solutions
**What it's for:** Data structures and algorithms — the coding portion of ML interviews.

**How to use it for ML prep:**
- ML interviews at top companies (Google, Meta, Amazon, Apple) include coding rounds. You need LeetCode.
- Focus on **Medium** difficulty. Easy problems are too simple; Hard problems are rare in interviews unless you're interviewing for pure SWE roles.
- Use the **"Blind 75"** list as your starting point — it covers the most common patterns.
- After Blind 75, filter by company tags for your target company.
- Spend **45 minutes max** per problem. If you're stuck, read the solution, understand it, then solve it again from scratch the next day.

**Recommended study plan:**
- **Week 1-2:** Arrays, Hash Maps, Two Pointers, Sliding Window (20-25 problems)
- **Week 3-4:** Trees, Graphs, BFS/DFS (20-25 problems)
- **Week 5-6:** Dynamic Programming (15-20 problems — focus on recognizing patterns)
- **Week 7-8:** Review weak areas, company-specific problems
- **Ongoing:** 1-2 problems daily to maintain sharpness

**ML-specific tips:** You'll rarely get ML-specific coding problems in LeetCode-style rounds. These rounds test general coding ability. Save ML knowledge for the ML-specific rounds.

---

### 2. HackerRank
**URL:** hackerrank.com
**Cost:** Free
**What it's for:** Coding practice, plus Python and ML-specific domains.

**How to use it for ML prep:**
- The **"30 Days of Code"** challenge is good for Python fundamentals if you're rusty.
- The **"Artificial Intelligence"** domain has ML-specific problems (regression, classification, computer vision).
- Many companies use HackerRank for their take-home coding assessments, so getting familiar with the interface is practical.
- The ML problems are more applied than LeetCode — you'll implement actual ML algorithms.

**Best for:** Python practice, ML-specific coding problems, familiarizing yourself with the HackerRank interface before company assessments.

---

### 3. CodeSignal
**URL:** codesignal.com
**Cost:** Enterprise-focused; no free individual tier (Build from $479/mo)
**What it's for:** Coding practice in a realistic interview environment.

**How to use it for ML prep:**
- Used by many companies (Uber, Dropbox, etc.) for automated coding assessments.
- The **Arcade mode** builds fundamentals; the **Company Practice** mode simulates real assessments.
- The interface is closer to a real coding environment than LeetCode.

**Best for:** Practicing timed coding assessments, especially if your target company uses CodeSignal.

---

## ML-Specific Practice

### 4. Kaggle
**URL:** kaggle.com
**Cost:** Free
**What it's for:** ML competitions, datasets, notebooks, and learning courses.

**How to use it for ML prep:**
- **Competitions:** Join 2-3 competitions in different domains (tabular, NLP, CV). You don't need to win — the goal is to go end-to-end: data exploration → feature engineering → model training → evaluation → submission.
- **Notebooks:** Study top-voted notebooks to learn how experienced practitioners approach problems. Pay attention to their EDA, feature engineering, and model selection.
- **Courses:** The free micro-courses cover specific skills (Pandas, ML, deep learning, feature engineering). Good for targeted skill-building.
- **Datasets:** Use for personal projects and practice. Having a Kaggle notebook portfolio demonstrates practical skills.

**Recommended competitions for interview prep:**
- Titanic (classic beginner, good for classification fundamentals)
- House Prices (regression, feature engineering)
- Any active NLP or CV competition (modern techniques)

**Time investment:** Spend 2-4 hours per week on Kaggle. Focus on learning patterns, not leaderboard position.

---

### 5. Google Colab + Personal Projects
**URL:** colab.research.google.com
**Cost:** Free (with GPU access)
**What it's for:** Running ML code, building projects, experimenting with models.

**How to use it for ML prep:**
- Build **3-5 end-to-end projects** that demonstrate different ML skills:
  - A classification project (tabular data, scikit-learn)
  - An NLP project (text classification or sentiment analysis with Transformers)
  - A computer vision project (image classification or object detection)
  - A recommendation system (collaborative filtering or content-based)
  - An ML system design project (end-to-end pipeline with monitoring)
- Each project should have: clear problem statement, data preprocessing, model comparison, evaluation, and a writeup.
- Use Colab for quick experiments; use GitHub for project organization.

**Why this matters:** Projects demonstrate practical skills that coding problems and theory questions can't. They're conversation starters in interviews.

---

### 6. Papers With Code
**URL:** paperswithcode.com
**Cost:** Free
**What it's for:** Finding state-of-the-art implementations, benchmarks, and datasets.

**How to use it for ML prep:**
- When you read a paper, check Papers With Code for implementations. Running the code deepens understanding.
- The **benchmarks** section shows what's state-of-the-art for each task — useful for knowing what's current.
- The **methods** section is a quick reference for specific techniques.

**Best for:** Finding implementations of papers you're reading, staying current with SOTA.

---

## System Design Practice

### 7. ML System Design Resources
**Primary resources:**
- **"Designing Machine Learning Systems" by Chip Huyen** — the book (see [Recommended Books](recommended-books.md))
- **Stanford CS 329S** (free lecture recordings) — ML systems course
- **machinelearninginterview.com** — practice problems and frameworks

**How to practice:**
- Practice with a **timer** — you have 35-45 minutes in a real interview.
- Use the **6-step framework** from the [Cheat Sheets](cheat-sheets.md) page.
- Practice with a friend or use voice recording — you need to articulate your thinking clearly.
- Cover these common systems: recommendation system, search ranking, ad click prediction, fraud detection, content moderation, feed ranking, spam classifier.

**Common system design questions to practice:**
1. Design a recommendation system for Netflix/YouTube
2. Design a search ranking system for an e-commerce site
3. Design a fraud detection system for a payment platform
4. Design a content moderation system for social media
5. Design an ad click-through rate prediction system
6. Design a real-time anomaly detection system

---

## SQL Practice

### 8. StrataScratch
**URL:** stratascratch.com
**Cost:** Free tier available; Premium for full access
**What it's for:** SQL interview questions from real companies.

**How to use it for ML prep:**
- Many ML interviews include SQL rounds, especially at data-heavy companies (Meta, Google, Amazon).
- Focus on **Medium** difficulty problems.
- Practice window functions, CTEs, and complex joins — these come up frequently.
- Filter by company to practice questions from your target company.

**Time investment:** 30 minutes daily for 2 weeks is usually enough to be SQL-ready.

---

### 9. DataLemur
**URL:** datalemur.com
**Cost:** Free
**What it's for:** SQL and data science interview questions with solutions.

**How to use it for ML prep:**
- Curated list of real interview questions from tech companies.
- Good explanations of solutions.
- Covers both SQL and probability/statistics questions.

**Best for:** Quick SQL practice with real interview questions.

---

## Behavioral Interview Practice

### 10. Interviewing.io
**URL:** interviewing.io
**Cost:** Free (AI + peer); Expert from $179/session; Coaching from $2,000/3 sessions
**What it's for:** Mock interviews with real engineers from top companies.

**How to use it for ML prep:**
- Practice ML system design interviews with experienced interviewers.
- Get real feedback on your communication and problem-solving approach.
- The anonymous format reduces anxiety.

**Best for:** High-fidelity practice when you're close to your interview date.

---

## Practice Schedule Template

**Daily (30-60 minutes):**
- 1 LeetCode problem (or 2 if Easy)
- Review flashcards for ML concepts

**Weekly (3-5 hours):**
- 1 ML system design practice session (45 minutes)
- 1 Kaggle notebook or personal project session (2-3 hours)
- 1 SQL practice session (30 minutes)

**Monthly:**
- Complete 1 end-to-end ML project
- Review and update your project portfolio
- Mock interview with a friend or on interviewing.io

**The week before your interview:**
- Review cheat sheets daily
- Practice 2 system design problems
- Review your projects and be ready to discuss them in depth
- Do 1-2 mock interviews
- Light LeetCode — don't try to learn new patterns

---

## What NOT to Do

- **Don't grind LeetCode for months** if your interview has minimal coding. Match your prep time to the interview format.
- **Don't skip system design practice.** Many candidates over-prepare for coding and under-prepare for system design.
- **Don't just watch Kaggle tutorials.** Implement things yourself. Copying someone's notebook doesn't build skill.
- **Don't neglect behavioral questions.** At most companies, behavioral fit is a real signal. Prepare stories using the STAR method.
- **Don't practice without reflection.** After each problem, note what pattern it used and when you'd apply it again.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key principle of deliberate practice for ML interview prep?", "options": ["Solve as many problems as possible without stopping", "Solve 50 problems with reflection and pattern recognition beats solving 200 problems mindlessly; after each problem identify what pattern it used and when you would see it again", "Only practice hard problems to maximize learning speed", "Practice only the day before the interview for maximum retention"], "correct": 1, "explanation": "Deliberate practice focuses on quality over quantity. After solving each problem, reflecting on the underlying pattern (two pointers, sliding window, dynamic programming) builds a mental library of approaches. This pattern recognition is what enables solving novel problems quickly in interviews."}, {"question": "What is the recommended approach for using Kaggle in interview preparation?", "options": ["Aim to win every competition you enter", "Join 2-3 competitions to go end-to-end (data exploration, feature engineering, model training, evaluation) and study top-voted notebooks to learn practitioner patterns, without focusing on leaderboard position", "Only use Kaggle for downloading datasets", "Skip Kaggle and focus only on LeetCode"], "correct": 1, "explanation": "Kaggle competitions provide end-to-end ML experience that coding problems cannot. The goal is learning the workflow, not winning. Studying top-voted notebooks reveals how experienced practitioners handle EDA, feature engineering, and model selection. Spending 2-4 hours per week on Kaggle builds practical skills."}, {"question": "Why is it important to practice ML system design with a timer and out loud?", "options": ["It is not important; silent practice is sufficient", "Thinking through a design silently is very different from articulating it to an interviewer; timing yourself to 35-45 minutes simulates real interview pressure and builds communication fluency", "You should never use a timer during practice", "System design does not need practice"], "correct": 1, "explanation": "In a real interview, you must articulate your thinking clearly within a strict time limit. Silent practice misses the communication challenge entirely. Speaking aloud reveals gaps in your understanding (if you cannot explain it simply, you do not understand it deeply) and builds the fluency needed for high-pressure interviews."}, {"question": "What should you do in the week before your interview?", "options": ["Study new topics intensively to cover gaps", "Review cheat sheets daily, practice 2 system design problems, review your projects in depth, do 1-2 mock interviews, and do light LeetCode without trying to learn new patterns", "Stop studying to rest completely", "Grind LeetCode hard problems for 8 hours daily"], "correct": 1, "explanation": "The week before an interview is consolidation time, not learning time. Reviewing cheat sheets reinforces key concepts. Practicing system designs maintains fluency. Reviewing projects prepares you for deep technical discussions. Light LeetCode maintains sharpness without the stress of learning new patterns under pressure."}, {"question": "What is a common mistake candidates make in ML interview preparation?", "options": ["Practicing too much system design", "Over-preparing for coding while under-preparing for system design, which is often the most weighted technical round in ML interviews", "Spending too much time on behavioral questions", "Reading too many research papers"], "correct": 1, "explanation": "Many candidates spend months grinding LeetCode while spending minimal time on system design practice. At most companies, the ML system design round carries equal or greater weight than coding for ML roles. Balancing preparation time across coding, system design, ML knowledge, and behavioral is critical."}]'></div>

<div class="flashcard-deck" data-deck-id="practice-platforms" data-cards='[{"front": "What is the key principle of deliberate practice for ML prep?", "back": "Solving 50 problems with reflection and pattern recognition beats 200 problems mindlessly. After each problem, identify what pattern it uses."}, {"front": "What is the recommended approach for using Kaggle in interview prep?", "back": "Join 2-3 competitions to go end-to-end. Study top-voted notebooks to learn practitioner patterns. Goal is learning workflow, not winning."}, {"front": "Why practice ML system design with a timer and out loud?", "back": "Thinking silently differs from articulating to an interviewer. Timing simulates real pressure. Speaking reveals gaps you cannot explain simply."}, {"front": "What should you do in the week before your interview?", "back": "Review cheat sheets, practice 2 system designs, review projects in depth, do 1-2 mock interviews, light LeetCode without learning new patterns."}, {"front": "What is a common mistake in ML interview preparation?", "back": "Over-preparing for coding while under-preparing for system design, which is often the most weighted technical round for ML roles."}, {"front": "What platforms are recommended for ML coding practice?", "back": "LeetCode (algorithms), Kaggle (end-to-end ML), HackerRank (SQL), and custom implementation practice on your own IDE for implement-from-scratch."}]'></div>
