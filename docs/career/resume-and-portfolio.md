---
title: "Resume & Portfolio"
tags:
  - career
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Resume & Portfolio

Your resume is the highest-leverage artifact in your job search. A strong resume gets you interviews; a weak one means you never get to demonstrate your skills. This page covers ML-specific resume conventions, portfolio signal ranking, and the realities of applicant tracking systems.

???+ eli5 "🧸 Explain Like I'm 5"
    A resume is like a movie trailer for your career — it should make a hiring manager say "I need to meet this person" in thirty seconds. For ML jobs, that means showing the models you built, the metrics that improved, and the data you worked with — not just listing tools. A portfolio of code on GitHub or a blog post about a project you shipped is like showing the actual movie clips — far more convincing than the trailer alone.

---

## ML Resume Anatomy

### Structure

The ideal ML resume is one page, single-column, with these sections in order:

1. **Header**: Name, email, LinkedIn, GitHub, personal site (optional)
2. **Summary** (optional, 2 lines): Only if you are career-switching or have a non-obvious background
3. **Experience**: 2–4 roles, most recent first
4. **Projects**: 1–3 significant ML projects (if not covered in experience)
5. **Education**: Degree, institution, year (GPA only if recent grad and > 3.5)
6. **Skills**: Languages, frameworks, tools — keep it scannable

### Impact Bullets with Metrics

Every bullet point in your experience section should follow this pattern:

> **[Action verb] + [what you built/improved] + [metric/impact]**

**Strong examples:**

- "Reduced inference latency by 40% by implementing INT8 quantization and KV cache optimization for a 7B parameter LLM serving system"
- "Designed and deployed a two-tower recommendation model serving 50M daily users, improving CTR by 12% over the collaborative filtering baseline"
- "Built an end-to-end RAG pipeline with hybrid search (dense + sparse retrieval) that reduced customer support resolution time by 30%"

**Weak examples:**

- "Worked on machine learning models" (no specificity)
- "Responsible for data pipeline maintenance" (passive, no impact)
- "Used PyTorch and TensorFlow" (tool listing, not accomplishment)

### Model-Scale Honesty

Interviewers will probe the scale of your work. Be precise and honest:

| What You Did | How to Describe It | How NOT to Describe It |
|--------------|-------------------|----------------------|
| Fine-tuned a pre-trained model | "Fine-tuned BERT-base for sentiment classification on a 50K-label dataset" | "Built a sentiment analysis model" |
| Used a pre-trained model with prompts | "Designed prompt engineering pipeline using GPT-4 for document summarization" | "Developed an AI summarization system" |
| Trained a model from scratch | "Trained a transformer-based model from scratch on 10M examples" | "Built a deep learning model" |
| Ran an existing pipeline | "Operated and monitored a production ML pipeline processing 1M predictions/day" | "Managed ML infrastructure" |

Misrepresenting your work will be caught during technical interviews. It is better to accurately describe a smaller contribution than to overstate a larger one.

### Resume Formatting

- **One page.** No exceptions for candidates with < 15 years of experience.
- **No graphics, charts, or skill bars.** ATS systems cannot parse them.
- **Standard fonts.** Use a clean, readable font (e.g., LaTeX default, Garamond, or Arial).
- **PDF format.** Always submit as PDF unless the application explicitly requires a different format.
- **Consistent tense.** Past tense for previous roles, present tense for current role.

---

## Portfolio Signal Ranking

Not all portfolio signals carry equal weight. Here is the hierarchy from strongest to weakest:

### Tier 1: Deployed Production System

The strongest signal. If you have built and deployed an ML system that serves real users, this is worth more than any Kaggle medal or OSS contribution. It demonstrates: end-to-end ownership, production engineering skills, understanding of real-world constraints.

**How to present it:**

- Describe the system architecture (briefly)
- Quantify the scale (users, QPS, data volume)
- State the impact (metrics improved, revenue generated)
- Link to a blog post or demo if available

### Tier 2: Significant Open-Source Contribution

Contributing to a major ML library (PyTorch, Hugging Face, scikit-learn, LangChain, vLLM) demonstrates: reading unfamiliar code, working in a team, understanding production-quality code. A merged PR to a well-known project is a strong signal.

**How to present it:**

- Link to the PR or issue
- Describe what you contributed and why
- Mention if it was a non-trivial contribution (new feature, not just a typo fix)

### Tier 3: Personal Project with Deployment

A project you built end-to-end and deployed (even on a small scale). This demonstrates initiative, full-stack ability, and genuine interest. Examples: a RAG chatbot deployed on your portfolio site, a fine-tuned model on Hugging Face, an ML-powered tool you built for a specific use case.

**How to present it:**

- Link to the GitHub repo and live demo
- Include a clear README explaining the approach
- Show the system working (screenshots, demo video, or live link)

### Tier 4: Kaggle Competition

Kaggle demonstrates data science skills — feature engineering, model selection, evaluation. However, it is ranked lower because Kaggle problems are well-defined, data is clean, and the gap between a Kaggle solution and a production system is large.

**How to present it:**

- Mention your ranking (top 5% or better is impressive)
- Describe the approach, not just the result
- Connect it to real-world applications if possible

### Tier 5: Course Certificates

The weakest signal. Certificates show you completed a course, but they do not demonstrate ability to build or ship. Include them only if you have nothing stronger. One exception: certificates from highly selective programs (e.g., Google ML residency, MLH fellowship) carry more weight.

---

## GitHub Hygiene

Your GitHub profile is often reviewed by interviewers. Keep it clean:

- **Pin your best repositories.** GitHub lets you pin 6 repos — choose the ones that best represent your ML skills.
- **Write clear READMEs.** Every pinned repo should have a README with: what it does, how to run it, what you learned, and (if applicable) results.
- **Remove or make private any embarrassingly low-quality repos.** A profile with 50 half-finished tutorials is worse than a profile with 3 polished projects.
- **Contribute to open source.** Even small contributions (documentation, bug fixes) to major projects signal engagement with the ML community.
- **Keep a consistent commit history.** Activity signals genuine interest. Long gaps followed by burst activity look like portfolio padding.

---

## Blog and Writing

A technical blog is a strong signal, especially for senior roles. It demonstrates: communication skills, depth of understanding, and genuine interest in the field.

**What to write about:**

- Implementations of papers you found interesting
- Explaining complex concepts in simple terms (e.g., "Attention mechanism explained with code")
- Post-mortems of projects (what worked, what did not)
- Comparisons of approaches you tried

**What NOT to write about:**

- Generic tutorials that already exist everywhere ("How to train a CNN in PyTorch")
- Low-effort posts with no original analysis
- Anything with errors or misconceptions (a bad blog post is worse than no blog)

---

## ATS Realities

Most applications go through an Applicant Tracking System (ATS) before a human sees them. Key realities:

- **Keywords matter.** If the job description mentions "PyTorch," "recommendation systems," and "A/B testing," make sure these appear in your resume.
- **Standard section headers.** Use "Experience," "Education," "Skills" — not creative alternatives. ATS systems look for these exact words.
- **No tables or columns.** Many ATS systems parse text linearly. Multi-column layouts can scramble your content.
- **File format.** PDF is safest, but some old ATS systems prefer .docx. Check the application instructions.
- **Referral > cold application.** A referral from a current employee bypasses many ATS filters. Network actively.

---

## Tailoring Your Resume

You should have a base resume that you customize for each application. Customization takes 15–30 minutes and can double your response rate:

1. **Mirror the job description.** If the JD emphasizes "distributed training," make sure your resume highlights your distributed training experience.
2. **Reorder bullets.** Put the most relevant bullet first under each role.
3. **Adjust the skills section.** If the JD mentions specific tools (e.g., MLflow, Spark), add them if you have experience.
4. **Update the summary.** If you include a summary, tailor it to the specific role and company.

---

## Common Mistakes

- **Listing every technology you have ever touched.** A skills section with 50 items signals breadth but no depth. Focus on what you are genuinely proficient in.
- **Describing responsibilities instead of impact.** "Responsible for model training" says nothing. "Trained and deployed a fraud detection model reducing losses by $2M/year" says everything.
- **Using vague quantifiers.** "Improved performance significantly" is meaningless. "Improved latency by 40%" is specific and verifiable.
- **Ignoring non-technical experience.** If you have experience leading teams, presenting to stakeholders, or driving product decisions, include it. Senior roles value these skills.
- **Never updating your resume.** Update it every 6 months, even if you are not actively looking. It is easier to update incrementally than to reconstruct from memory.

## Connections

- **[Take-Home Assignments](take-home-assignments.md)**: The take-home is an extension of your portfolio — how to present your work.
- **[Offer Negotiation](offer-negotiation.md)**: A strong resume gets you in the door; negotiation determines your comp.
- **[Role-Based Tracks](../study-plans/role-based-tracks.md)**: Different roles value different portfolio signals.
- **[Practice Platforms](../resources/practice-platforms.md)**: Where to build your coding and ML skills.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most common resume mistake that causes strong ML candidates to be filtered out before interviews?", "options": ["Using the wrong font", "Writing vague, responsibility-focused bullets (Worked on recommendation system) instead of impact-focused bullets with metrics (Increased CTR 15% by deploying two-tower retrieval model, serving 10M QPS)", "Resume is too short", "Not listing every technology used"], "correct": 1, "explanation": "The most damaging mistake is vague, responsibility-focused bullets that do not show impact. Compare: &#39;Worked on recommendation system&#39; (tells me nothing) vs. &#39;Increased CTR 15% by deploying two-tower retrieval model serving 10M QPS, reducing p99 latency from 200ms to 50ms&#39; (shows impact, scale, technical depth, and business outcome). Recruiters and hiring managers scan resumes in 15-30 seconds - if your bullets do not immediately convey impact with metrics, you will be filtered out even if you did great work."}, {"question": "Why is a portfolio (GitHub, blog, Kaggle) increasingly important for ML roles?", "options": ["Portfolios are not important", "Portfolios provide tangible proof of ML skills - showing code quality, problem-solving approach, and communication ability - which is especially crucial for candidates without traditional ML backgrounds or at career transition points", "Companies do not look at portfolios", "Portfolios only matter for junior roles"], "correct": 1, "explanation": "Portfolios provide proof that resumes cannot. For candidates transitioning from software engineering to ML, self-taught candidates, or new grads without internships, a strong portfolio (well-documented Kaggle competition, blog explaining a research paper implementation, open-source contribution) demonstrates: (1) real ML skills beyond bullet points, (2) code quality and engineering practices, (3) ability to communicate technical concepts, and (4) genuine interest beyond interview prep. Many hiring managers specifically look for portfolios when evaluating non-traditional candidates."}]'></div>

<div class="flashcard-deck" data-deck-id="resume-and-portfolio" data-cards='[{"front": "What is the most common resume mistake for ML candidates?", "back": "Writing vague, responsibility-focused bullets (Worked on recommendation system) instead of impact-focused bullets with metrics (Increased CTR 15% by deploying two-tower retrieval model serving 10M QPS)."}, {"front": "Why is a portfolio increasingly important for ML roles?", "back": "It provides tangible proof of ML skills - code quality, problem-solving approach, and communication ability - crucial for non-traditional candidates."}, {"front": "What should you prioritize in your resume bullets?", "back": "Impact with metrics: quantify results (CTR, latency, scale), name specific techniques (two-tower, GBDT, transformers), and mention business outcomes."}, {"front": "What technical projects should you feature in an ML portfolio?", "back": "End-to-end projects showing data collection, exploration, modeling, evaluation, and deployment. Include code, writeups, and results. Kaggle competitions and open-source contributions also count."}, {"front": "How should ML projects on a resume be structured?", "back": "Use STAR format: Situation (problem context), Task (your goal), Action (techniques used), Result (quantified impact). Each bullet should convey what you did, how you did it, and what changed."}, {"front": "What is a common portfolio mistake for ML candidates?", "back": "Only showing final results without the process. Interviewers want to see your thinking: how you explored data, what approaches you tried and discarded, and why you made each decision."}]'></div>
