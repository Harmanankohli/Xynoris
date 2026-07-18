---
title: Leadership Principles
tags:
  - behavioral
  - leadership-principles
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Leadership Principles

Top tech companies evaluate candidates against leadership principles and cultural values. Understanding these — and preparing stories that map to them — gives you a significant advantage. This page covers the major frameworks: Amazon's Leadership Principles, Google's hiring attributes, and how to prepare for each.

???+ eli5 "🧸 Explain Like I'm 5"
    Companies like Amazon write down the rules of how they want everyone to act — like a team's playbook. "Always put the customer first" or "own your mistakes." In interviews, they ask you stories to check if you already act that way naturally. If you know the playbook before you walk in, you can pick your best real stories that show you already live by those rules — instead of scrambling to think on the spot.

## Company Values Map

```mermaid
flowchart TB
    subgraph Amazon["Amazon LPs"]
        Customer["Customer Obsession"]
        Ownership["Ownership"]
        Action["Bias for Action"]
        Deep["Dive Deep"]
        Backbone["Disagree & Commit"]
    end
    subgraph Google["Google Attributes"]
        Cognitive["Cognitive Ability"]
        Knowledge["Role Knowledge"]
        Lead["Leadership"]
        Googley["Googleyness"]
    end
    subgraph Meta["Meta Values"]
        Fast["Move Fast"]
        Bold["Be Bold"]
        Impact["Long-term Impact"]
        Build["Build Awesome"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Amazon Leadership Principles

Amazon's LPs are the most well-known framework. Every interviewer in your loop will be assigned 2-3 LPs to evaluate, and your answers must clearly demonstrate those principles. Here are the LPs most relevant to ML roles, with sample answers.

### Customer Obsession

**What it means:** You start with the customer and work backwards. You actively work to earn and keep customer trust.

**Sample Answer:**

"During a model retraining cycle, I noticed that our recommendation model was optimizing for click-through rate, but our customer satisfaction surveys were declining. I dug into the data and found the model was learning to recommend clickbait — high CTR but low post-click engagement. I proposed adding a post-click engagement signal (time on page, return visits) as a co-optimization target. The dual-objective model reduced CTR by 3% but increased 30-day retention by 8%. I presented the customer impact data to leadership to justify the tradeoff."

**How to prepare:** For every project, ask yourself: "Who was the end customer, and how did my work improve their experience?"

### Ownership

**What it means:** Leaders are owners. They think long-term and don't sacrifice long-term value for short-term results. They act on behalf of the entire company, not just their own team.

**Sample Answer:**

"I noticed that three different teams at our company were independently building similar feature engineering pipelines for tabular data. Each team was spending 2-3 weeks on the same preprocessing logic. Nobody asked me to fix this, but I saw the waste. I proposed a shared feature engineering library, built a prototype in two weeks, and presented it at our ML guild meeting. Two teams adopted it immediately, and the third joined after seeing the maintenance benefits. The library saved an estimated 6 person-weeks per quarter across the org."

### Bias for Action

**What it means:** Speed matters in business. Many decisions are reversible and don't need extensive study. You value calculated risk-taking.

**Sample Answer:**

"During an on-call rotation, I discovered that our model's inference latency had spiked by 40% after an upstream data change. The 'correct' process was to file a ticket and wait for the upstream team to investigate — estimated turnaround, three days. Instead, I immediately rolled back the model to the previous checkpoint to restore service, then investigated the root cause myself. I found the issue — a new categorical feature with 10x more categories than expected — and proposed a fix to the upstream team with a concrete suggestion. The full fix was deployed the next day instead of waiting a week."

### Dive Deep

**What it means:** You operate at all levels, stay connected to the details, and audit frequently. No task is beneath you.

**Sample Answer:**

"Our model's AUC had been slowly declining over three months — from 0.89 to 0.86. The team assumed it was data drift and planned to retrain. I wasn't convinced. I spent two days examining the raw feature distributions, the training pipeline, and the label generation logic. I found that a schema change in our data warehouse had silently introduced null values for a key feature, which the pipeline was filling with zeros. This was distorting the model's learned weights for that feature. Fixing the null handling restored the AUC to 0.88 without retraining. If I'd accepted the 'data drift' explanation, we would have retrained on bad data and the problem would have persisted."

### Have Backbone; Disagree and Commit

**What it means:** You respectfully challenge decisions when you disagree, even when doing so is uncomfortable. Once a decision is made, you commit wholly.

**Sample Answer:**

"Our team was deciding between building a custom model serving solution or using a managed service. I believed the managed service had hidden costs that would bite us later — vendor lock-in, limited customization, and unpredictable pricing at scale. I documented my concerns with specific cost projections and presented them to the team. After discussion, the team decided to go with the managed service for faster time-to-market. I disagreed but committed fully — I led the integration, built the deployment pipeline, and made it work as well as possible. Eight months later, when the costs did escalate as I'd predicted, I was brought in to lead the migration to a custom solution. My earlier analysis was still relevant and accelerated the migration."

### Deliver Results

**What it means:** You focus on the key inputs and deliver them with the right quality and in a timely fashion. Despite setbacks, you rise to the occasion and never settle.

**Sample Answer:**

"I was responsible for shipping a new fraud detection model by end of quarter. Two weeks before the deadline, we discovered that our labeled training data had a class imbalance problem we hadn't anticipated — fraud cases were 0.1% of the dataset. The model was essentially predicting 'not fraud' for everything and getting 99.9% accuracy. In the remaining time, I implemented SMOTE oversampling, adjusted the loss function with class weights, and added a precision-recall optimization loop. I also built a monitoring dashboard for the production deployment. The model shipped on time, catching 34% more fraud than the previous system while maintaining a false positive rate under 0.5%."

## Google's Hiring Attributes

Google evaluates candidates on four core attributes. These overlap with Amazon's LPs but have a distinct flavor.

### General Cognitive Ability

Not raw IQ — Google wants to see how you approach novel problems. They evaluate your problem-solving process, not just the answer.

**How to demonstrate:** Walk through your reasoning aloud. When answering technical behavioral questions, explain *why* you made each decision, not just *what* you did. Show that you consider multiple approaches and reason about tradeoffs.

**Sample framing:** "I considered three approaches: X, Y, and Z. I chose X because the latency constraint was the binding constraint, and X was the only option that could meet it without sacrificing accuracy below our threshold."

### Role-Related Knowledge

Do you have the depth needed for the specific role? For ML roles, this means demonstrating expertise in the relevant technical areas.

**How to demonstrate:** Be specific about technical choices. Don't say "I used a deep learning model" — say "I used a transformer with multi-head attention because the sequential relationships in the data were more important than the absolute feature values, and the attention weights gave us interpretability for the compliance team."

### Leadership

Google's version of leadership is about emergent leadership — stepping up when needed, not waiting for a title.

**Sample Answer:**

"During a model review, I noticed that our evaluation methodology had a subtle bug — we were computing metrics on a test set that had temporal leakage from the training data. Nobody else had caught it. I flagged it in the review, proposed a corrected evaluation pipeline, and volunteered to re-run all recent experiments. This changed the model rankings and led to a different model being deployed — but it was the right model."

### Googleyness

This is Google's culture fit. They look for: comfort with ambiguity, bias toward collaboration, humility, and valuing diverse perspectives.

**Sample Answer:**

"When I joined the team, I was the only ML engineer in a group of backend engineers. Instead of trying to assert ML expertise, I spent my first month learning the existing systems and asking questions. I paired with engineers on non-ML tasks to build trust. When I eventually proposed ML solutions, the team was receptive because they knew I understood their constraints. The collaboration led to a hybrid rule-based + ML system that was more robust than either approach alone."

## Mapping Stories to Principles

Build a mapping table before your interview:

| Your Story | Amazon LPs It Covers | Google Attributes |
|------------|---------------------|-------------------|
| Fraud detection model fix | Dive Deep, Deliver Results | Role-Related Knowledge |
| Feature engineering library | Ownership, Think Big | Leadership |
| Stakeholder communication | Customer Obsession | Googleyness |
| Model evaluation methodology | Have Backbone, Dive Deep | General Cognitive Ability |

One story can cover multiple principles. When telling it, emphasize the principle the interviewer is evaluating — shift the weight of your narrative.

## How to Research a Company's Values

1. **Read the company's careers page** — most publish their values explicitly
2. **Read engineering blog posts** — they reveal what the company actually celebrates
3. **Talk to current employees** — ask "what gets rewarded here?"
4. **Glassdoor reviews** — filter for ML/data science roles specifically
5. **The job description** — it often encodes values in the requirements ("self-starter" = ownership, "fast-paced environment" = bias for action)

## Company-Specific Tips

### Amazon
- Every LP interviewer will ask about a specific LP. Make sure your answer *explicitly* names the principle if you can work it in naturally.
- Amazon loves quantified results. Every story should have numbers.
- "Customer" at Amazon can mean end users, internal teams, or downstream services. Clarify who your customer was.

### Google
- Google values intellectual humility. Saying "I was wrong" or "I learned X" is a strength, not a weakness.
- They care about scale. If your project affected 100 users, explain why that scope was appropriate.
- Show you can navigate ambiguity — Google's projects often don't have clear specs.

### Meta
- Meta emphasizes "Move Fast" and "Be Bold." Show you can ship quickly and take calculated risks.
- They care about impact at scale. Quantify your work in terms of users affected.
- Show you can work across the stack — Meta values engineers who can go beyond their narrow specialty.

### Apple
- Apple values attention to detail and craft. Your stories should show you care about quality.
- They care about privacy and user trust. If you have stories about data ethics or privacy-preserving ML, bring them up.
- Show you can work in secrecy — Apple's culture values discretion about unreleased products.

## Preparation Checklist

- [ ] Research the company's specific values/LPs
- [ ] Map your story bank to each principle (aim for 2+ stories per principle)
- [ ] Practice each story with emphasis on different principles
- [ ] Prepare quantified results for every story
- [ ] For Amazon: know which LP each interviewer is evaluating (recruiter usually tells you)
- [ ] For Google: prepare to walk through your reasoning process, not just outcomes
- [ ] Have at least one story about failure, one about conflict, and one about ambiguity

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does Amazon structure its behavioral interview evaluation across interviewers?", "options": ["Each interviewer evaluates all leadership principles", "Each interviewer is assigned 2-3 specific leadership principles to evaluate", "The hiring manager evaluates all principles alone", "Interviewers pick principles randomly on the day"], "correct": 1, "explanation": "Amazon assigns each interviewer 2-3 specific LPs to evaluate. This means every answer must clearly demonstrate those principles, and candidates should ask their recruiter which LPs each interviewer is focused on."}, {"question": "In the Google \"General Cognitive Ability\" evaluation, what are interviewers actually assessing?", "options": ["Raw IQ and problem-solving speed", "How you approach novel problems and your reasoning process", "Your ability to memorize algorithmic solutions", "Your knowledge of Google&#39;s internal tools"], "correct": 1, "explanation": "Google explicitly does not evaluate raw IQ. They want to see how you reason through novel problems — walking through your thought process, considering multiple approaches, and reasoning about tradeoffs."}, {"question": "What is the key difference between Amazon&#39;s and Google&#39;s view of leadership?", "options": ["Amazon values titles while Google does not", "Amazon emphasizes long-term ownership; Google emphasizes emergent leadership — stepping up when needed regardless of title", "They are identical in practice", "Google does not evaluate leadership"], "correct": 1, "explanation": "Amazon&#39;s Ownership LP focuses on thinking long-term and acting on behalf of the company. Google&#39;s Leadership attribute is about emergent leadership — taking initiative when you see a problem, not waiting for a formal role or title."}, {"question": "When preparing stories for a Meta interview, which emphasis is most aligned with their values?", "options": ["Detailed long-term planning and risk avoidance", "Moving fast, being bold, and demonstrating impact at scale", "Hierarchical decision-making and formal processes", "Privacy-first design and discretion"], "correct": 1, "explanation": "Meta emphasizes \"Move Fast\" and \"Be Bold.\" They want to see candidates who ship quickly, take calculated risks, and quantify their impact in terms of users affected at scale."}, {"question": "What is the recommended strategy for mapping stories to leadership principles?", "options": ["Create one unique story per principle with no overlap", "Build a mapping table where one story can cover multiple principles, shifting narrative emphasis based on what&#39;s being evaluated", "Only prepare stories for the most commonly asked principles", "Memorize a separate story for every possible question"], "correct": 1, "explanation": "The guide recommends building a mapping table where stories cover multiple principles. When telling a story, you shift the weight of your narrative to emphasize the specific principle the interviewer is evaluating, making your preparation more efficient."}]'></div>

<div class="flashcard-deck" data-deck-id="leadership-principles" data-cards='[
  {"front": "How does Amazon structure behavioral interviews across interviewers?", "back": "Each interviewer is assigned 2-3 specific leadership principles to evaluate. Every answer must clearly demonstrate those assigned principles."},
  {"front": "What is the key difference between Amazon Ownership and Google Leadership?", "back": "Amazon Ownership focuses on long-term thinking and acting on behalf of the company. Google Leadership is about emergent leadership — stepping up regardless of title."},
  {"front": "What does Amazon's Dive Deep principle mean in practice?", "back": "Leaders operate at all levels, stay connected to details, and audit frequently. No task is beneath them. Dig into raw data when performance degrades."},
  {"front": "What does Amazon's Disagree and Commit principle require?", "back": "Respectfully challenge decisions when you disagree. Once a decision is made, commit wholly regardless of your prior position."},
  {"front": "What does Google's Googleyness evaluate?", "back": "Intellectual humility, comfort with ambiguity, collaborative problem-solving, and doing the right thing when no one is watching."},
  {"front": "What are Google's four core hiring attributes?", "back": "General Cognitive Ability, Role-Related Knowledge, Leadership (emergent), and Googleyness (culture fit including humility and collaboration)."},
  {"front": "How should you map stories to leadership principles before an interview?", "back": "Build a mapping table of your stories to the principles they cover. One story can cover multiple principles — shift emphasis based on what is being evaluated."}
]'></div>
