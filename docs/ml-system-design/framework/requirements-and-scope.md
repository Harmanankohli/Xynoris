---
title: Requirements & Scope
tags:
  - ml-system-design
  - framework
  - requirements
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Requirements & Scope

The first 5 minutes of any ML system design interview set the trajectory for the entire session. Requirements clarification isn't bureaucratic overhead — it's the step that determines whether you're solving the right problem. A perfect model optimizing the wrong objective is worthless. A "good enough" model solving a precisely defined problem ships and creates value.

This step is where you demonstrate **product sense, systems thinking, and communication skills** — the three traits that separate senior ML engineers from model tuners.

???+ eli5 "🧸 Explain Like I'm 5"
    Before you design anything, you need to know what "good" looks like. Does "design a search system" mean a tiny internal tool or Google-scale? Should it optimize for speed or accuracy? What happens if it's wrong — is it mildly annoying or a safety issue? Asking these questions upfront prevents you from spending 40 minutes designing the wrong thing beautifully. Every senior engineer has a story about building something technically perfect that solved the wrong problem.

---

## Why This Step Matters

Consider two candidates asked to "design a recommendation system for an e-commerce platform":

**Candidate A** jumps straight into two-tower models, embedding dimensions, and negative sampling strategies. They spend 30 minutes on model architecture. At minute 35, the interviewer asks "what about cold-start users?" and the candidate scrambles.

**Candidate B** spends 4 minutes asking: "What's the primary surface — homepage carousel or product detail page? What's the latency budget? Are we optimizing for click-through rate or purchase conversion? How many SKUs do we have? What does cold start look like — new users or new products?" They then design a system grounded in real constraints.

Candidate B gets the offer. Not because they know more ML, but because they solve the *right* problem.

---

## Functional vs. Non-Functional Requirements

Every ML system has two categories of requirements. Failing to address either one is a red flag.

```mermaid
flowchart TD
    A["Vague Prompt\n'Build a recommendation system'"] --> B["Ask Clarifying\nQuestions"]
    B --> C["Functional\nRequirements"]
    B --> D["Non-Functional\nRequirements"]
    C --> C1["Task type, I/O,\nobjective, scope"]
    D --> D1["Latency, scale,\ncost, privacy"]
    C1 --> E["Scoped Problem\nStatement"]
    D1 --> E
    E --> F["Constraints\nSummary"]
    F --> G["Proceed to\nMetrics & Design"]

    style A fill:#D9534F,color:#fff
    style E fill:#50B86C,color:#fff
    style F fill:#4A90D9,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Functional Requirements

What the system *does* — the ML task itself.

| Dimension | Questions to Clarify | Example (Recommendation) |
|---|---|---|
| **Task type** | Classification, ranking, generation, retrieval? | Ranking top-K items from a catalog |
| **Input/Output** | What goes in? What comes out? | User context → ordered list of product IDs |
| **Objective** | What are we optimizing for? | Purchase probability, not just clicks |
| **Scope** | All users? Specific segments? | All logged-in users; anonymous users get popularity-based fallback |
| **Freshness** | How quickly must the model react to new data? | New items should appear within 24 hours |

### Non-Functional Requirements

How the system *behaves* in production — the engineering constraints.

| Dimension | Questions to Clarify | Example |
|---|---|---|
| **Latency** | p50, p99? End-to-end or just model? | < 200ms p99 end-to-end for the API |
| **Availability** | Uptime target? | 99.9% (allows ~43 min downtime/month) |
| **Scale** | QPS, data volume, user base? | 50K QPS peak, 100M monthly active users |
| **Cost** | Inference cost budget? GPU constraints? | < $0.001 per 1K inferences |
| **Privacy** | PII handling, data residency? | GDPR compliance; no user data leaves EU |
| **Fairness** | Protected groups? Equity constraints? | Recommendations should not discriminate by demographics |

---

## Scale Estimation: Back-of-the-Envelope Calculations

Interviewers expect you to reason about scale with rough math. This isn't about exact numbers — it's about showing you think about production constraints.

### QPS Estimation

```text
Given:
  - 100M monthly active users (MAU)
  - Average user makes 5 requests/day

Daily requests = 100M × 5 = 500M requests/day
Average QPS    = 500M / 86,400 ≈ 5,800 QPS
Peak QPS       = 3–5× average ≈ 17K–29K QPS
```

### Data Volume Estimation

```text
Given:
  - 500M events/day
  - Each event ≈ 1 KB (user_id, item_id, timestamp, action, features)

Daily data   = 500M × 1 KB = 500 GB/day
Monthly data = 500 GB × 30 = 15 TB/month
Annual data  = 15 TB × 12 = 180 TB/year
```

### Storage Estimation

```text
Given:
  - 2 years of training data retention
  - Feature store: 100 features × 100M users × 1 KB = 100 GB
  - Model artifacts: ~1 GB per version × 50 versions = 50 GB

Raw event storage   = 180 TB × 2 = 360 TB
Feature store       = 100 GB (hot) + 1 TB (historical)
Model registry      = 50 GB
Total               ≈ 360–400 TB
```

### Compute Estimation

```text
Given:
  - Model: 100M parameter neural net
  - Training: 3 epochs over 500M samples/day
  - GPU: NVIDIA A100 (~312 TFLOPS, effective ~200 TFLOPS for training)

FLOPs per sample   ≈ 2 × 100M (forward) + 4 × 100M (backward) = 600M FLOPs
Total FLOPs/day    = 500M × 600M × 3 = 9 × 10^17 FLOPs
GPU-seconds/day    = 9 × 10^17 / 200 × 10^12 = 4,500 GPU-seconds ≈ 1.25 GPU-hours

This is surprisingly cheap for training. Inference is usually the cost driver:
  - 5,800 QPS × 1 ms latency = 5.8 GPU-seconds/second ≈ 6 concurrent GPUs
  - With batching and optimization, perhaps 2–4 GPUs
```

### The Estimation Formula

Always follow this pattern:

1. **Start from users/traffic** — MAU, DAU, requests per user per day
2. **Derive QPS** — total requests / seconds in a day, then apply peak multiplier (3–5×)
3. **Estimate data volume** — events per day × bytes per event
4. **Estimate storage** — retention period × daily volume + feature store + models
5. **Estimate compute** — training FLOPs + inference GPU-hours

---

## Constraint Discovery

Constraints shape architecture more than any model choice. Here's a systematic way to surface them.

### Online vs. Offline Inference

| Factor | Online (Real-Time) | Offline (Batch) |
|---|---|---|
| **Latency** | < 100ms–1s | Minutes to hours |
| **Use case** | Search ranking, ad targeting, fraud detection | Email recommendations, nightly reports |
| **Infrastructure** | Feature store, model serving, auto-scaling | Spark/Flink jobs, scheduled pipelines |
| **Cost** | Higher (always-on GPUs, low-latency features) | Lower (spot instances, bulk processing) |
| **Freshness** | Real-time features possible | Features lag by hours |

Many systems use a **hybrid**: pre-compute expensive features offline, combine with real-time signals at serving time.

### Cold Start

The cold-start problem has three variants — address all of them:

| Variant | Problem | Solutions |
|---|---|---|
| **New users** | No interaction history | Demographics, popularity-based, onboarding survey, bandit exploration |
| **New items** | No engagement signals | Content-based features, metadata similarity, editorial boost |
| **New platform** | No data at all | Transfer learning, pre-trained models, rule-based heuristics, synthetic data |

### Fairness and Bias

Don't treat fairness as an afterthought. Discuss it during requirements:

- **Who might be harmed?** Underrepresented groups, minority content creators, new users
- **What's the fairness metric?** Demographic parity, equalized odds, individual fairness
- **What's the trade-off?** Fairness constraints often reduce overall accuracy slightly — is the stakeholder willing to accept that?

---

## Template: 10 Clarifying Questions for Any ML Problem

Use this as your mental checklist. You won't ask all 10 — pick the 5–6 most relevant to the specific problem.

| # | Category | Question | Why It Matters |
|---|---|---|---|
| 1 | **Objective** | What business metric are we trying to improve? | Anchors every downstream decision |
| 2 | **Users** | Who are the users and how do they interact? | Determines input signals and UX constraints |
| 3 | **Scale** | What's the QPS, data volume, and user base? | Shapes infrastructure choices |
| 4 | **Latency** | What's the latency budget for a single request? | Online vs. offline, model complexity ceiling |
| 5 | **Data** | What data is available now? What can we collect? | Determines feasible approaches |
| 6 | **Freshness** | How quickly must the model adapt to new patterns? | Retraining cadence, feature freshness |
| 7 | **Cold start** | How do we handle new users/items? | Coverage and user experience on day one |
| 8 | **Constraints** | Privacy, fairness, regulatory requirements? | Hard constraints that shape architecture |
| 9 | **Baseline** | Is there an existing system? What's the current approach? | Know your improvement target |
| 10 | **Iteration** | How will we evaluate and iterate post-launch? | A/B testing, monitoring, feedback loops |

### How to Use This Template

1. **Pick 5–6 questions** based on the problem statement. Skip the ones that are obvious from context.
2. **Ask them naturally**, not as a checklist. Weave them into a conversation: "Before I dive into the model, I want to understand the latency constraints — are we serving this in real-time or as a batch job?"
3. **Write down the answers visibly.** Whiteboard, shared doc, or verbal summary: "So we have 50K QPS, 200ms budget, optimizing for purchase conversion. Let me proceed with those assumptions."
4. **Flag assumptions.** If the interviewer doesn't know an answer, state your assumption and move on: "I'll assume 100M monthly active users — we can refine this later."

---

## GenAI Variant: Requirements for LLM-Based Systems

When the problem involves LLMs or generative AI, add these dimensions to your requirements discussion.

### Cost Per Query

LLM inference is expensive. Always estimate it:

```text
Given:
  - Input: 2,000 tokens (system prompt + user query + context)
  - Output: 500 tokens
  - Model: GPT-4 class (~$30 / 1M input tokens, ~$60 / 1M output tokens)

Cost per query = (2,000 × $30 / 1M) + (500 × $60 / 1M)
               = $0.06 + $0.03
               = $0.09 per query

At 1M queries/day = $90,000/day = $2.7M/month
```

This immediately raises the question: can we use a smaller model for most queries and reserve the large model for complex cases? (Answer: yes — this is model routing.)

### Hallucination Tolerance

| Application | Tolerance | Approach |
|---|---|---|
| Creative writing | High | Minimal guardrails |
| Customer support | Medium | Grounding in knowledge base, human review for escalation |
| Medical/legal advice | Very low | Retrieval-augmented generation, confidence thresholds, mandatory disclaimers |
| Financial reporting | Zero | Deterministic templates, LLM for draft only, human approval required |

### Context Window

| Constraint | Implication |
|---|---|
| **Input length** | How much context can we fit? Does the entire document fit, or do we need chunking? |
| **Cost sensitivity** | Longer context = higher cost. Optimize by selecting only relevant chunks (RAG) |
| **Latency** | Longer input = slower inference (attention is O(n²)) |
| **Quality** | "Lost in the middle" problem — models attend more to the beginning and end of context |

### GenAI-Specific Questions to Add

1. What's the acceptable latency for a response? (Streaming vs. complete response)
2. Do we need citations/sources for generated content?
3. What's the fallback when the LLM is uncertain or the answer isn't in the knowledge base?
4. Are there content safety requirements? (Toxicity, bias, PII leakage)
5. Do we need to support multi-turn conversations? (Session state management)

---

## Anti-Patterns

These are the most common ways candidates fail at this step.

### 1. Jumping to the Model

**Symptom:** "I'd use a transformer-based model with attention over user history..." (2 minutes into the interview)

**Why it fails:** You're solving an ill-defined problem. The model is one component of a system — you need to understand the system first.

**Fix:** Spend 3–5 minutes on requirements. State your understanding of the problem, ask 5–6 clarifying questions, summarize constraints, then proceed.

### 2. Asking Too Many Questions

**Symptom:** 10 minutes of questions with no synthesis. The interviewer starts looking at the clock.

**Why it fails:** You're gathering information without processing it. The interview is a conversation, not an interrogation.

**Fix:** Ask 5–6 high-impact questions, then summarize: "Let me restate what I've heard — here's my understanding of the problem and constraints." This transitions into design.

### 3. Ignoring Non-Functional Requirements

**Symptom:** Detailed discussion of model architecture with no mention of latency, scale, or cost.

**Why it fails:** In production, a model that can't serve at the required latency or cost is useless. The interviewer is evaluating your ability to build *systems*, not just train models.

**Fix:** Explicitly discuss latency budget, QPS, and cost early. These constraints filter out most model options.

### 4. No Scope

**Symptom:** "I'll design the entire recommendation system including search, ranking, re-ranking, personalization, and A/B testing framework."

**Why it fails:** In 45 minutes, you can do justice to 2–3 components. Trying to cover everything means you cover nothing well.

**Fix:** "I'll focus on the ranking stage, assuming we have a retrieval system that generates candidate items. This is where the highest-leverage modeling decisions happen."

### 5. Treating Requirements as a Checklist

**Symptom:** Rapid-fire questions without connecting answers to design implications.

**Why it fails:** Each answer should constrain your design. If the latency budget is 50ms, that eliminates deep neural networks. If the catalog is 10B items, that requires ANN retrieval. Show the interviewer you're *thinking*, not just collecting.

**Fix:** After each answer, briefly note the implication: "With 50ms latency, I'll need to use a lightweight model — a gradient-boosted tree or a small two-tower network."

---

## Interview Angle

### What Interviewers Evaluate

| Signal | What They're Looking For |
|---|---|
| **Product sense** | Can you translate a business problem into an ML problem? |
| **Communication** | Do you ask clear questions and synthesize answers? |
| **Systems thinking** | Do you consider scale, latency, cost — not just accuracy? |
| **Prioritization** | Can you scope the problem to fit the time constraint? |
| **Assumption management** | Do you state assumptions and get buy-in before proceeding? |

### Sample Annotated Response

> **Interviewer:** "Design a system to detect fraudulent transactions for a payment platform."
>
> **You:** "Great — let me ask a few questions to scope this properly. *(Communication: shows structure)*
>
> First, what's the primary business objective — is it minimizing financial loss from fraud, or minimizing false positives that block legitimate transactions? *(Product sense: identifies the core trade-off)*
>
> I'll assume both matter but we're optimizing for recall of fraud with a guardrail on false positive rate. *(Assumption management: states and moves forward)*
>
> What's the scale — how many transactions per second? *(Systems thinking: production constraints)*
>
> I'll assume 10K TPS with peaks at 30K TPS. At that scale, our latency budget is probably under 50ms per transaction — we can't hold up a payment for a model to think. *(Scale estimation: shows back-of-envelope thinking)*
>
> For data, I'll assume we have historical transaction logs with labels from chargebacks and manual reviews. The label delay is important — chargebacks take 30–90 days, so our training signal is inherently delayed. *(Constraint discovery: surfaces a non-obvious problem)*
>
> Let me summarize: we're building a real-time fraud detection system at 30K peak TPS, 50ms latency budget, optimizing for fraud recall with a false positive guardrail, dealing with delayed labels. I'll focus on the model and feature pipeline — shall I start with features? *(Synthesis: demonstrates the transition from requirements to design)*"

This response takes 3–4 minutes and covers the critical requirements. Notice how each question constrains the subsequent design. The candidate hasn't mentioned a single model name — and that's exactly right at this stage.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In an ML system design interview, why is it better to spend 3-5 minutes on requirements before discussing model architecture?", "options": ["It wastes time so the interviewer sees you are thorough", "It ensures you solve the right problem and constrains downstream design choices", "Interviewers grade requirements questions separately from the design", "It lets you show off knowledge of business metrics"], "correct": 1, "explanation": "Requirements clarification determines whether you are solving the right problem. Every answer constrains subsequent design choices — a 50ms latency budget eliminates deep neural nets, and a 10B-item catalog requires ANN retrieval. Solving the wrong problem perfectly is worthless."}, {"question": "Which of the following is a non-functional requirement for an ML system?", "options": ["The model ranks top-K items from a catalog", "The API must return predictions within 200ms at p99", "The system optimizes for purchase probability", "The model accepts user context and outputs product IDs"], "correct": 1, "explanation": "Non-functional requirements describe how the system behaves in production — latency, availability, scale, cost, and privacy. The other options are functional requirements that describe what the system does (task type, I/O, objective)."}, {"question": "Given 100M monthly active users each making 5 requests per day, what is the approximate peak QPS (assuming a 3-5x peak multiplier)?", "options": ["~5,800 QPS", "~17,000-29,000 QPS", "~500,000 QPS", "~100,000 QPS"], "correct": 1, "explanation": "Daily requests = 100M × 5 = 500M. Average QPS = 500M / 86,400 ≈ 5,800. Applying a 3-5x peak multiplier gives 17,000-29,000 QPS. The average QPS alone (5,800) is not the peak."}, {"question": "What are the three variants of the cold-start problem that should all be addressed during requirements?", "options": ["Model cold start, feature cold start, data cold start", "New users, new items, new platform", "Slow users, fast users, inactive users", "Training cold start, serving cold start, monitoring cold start"], "correct": 1, "explanation": "The three cold-start variants are new users (no interaction history), new items (no engagement signals), and new platform (no data at all). Each requires different solutions — demographics or popularity for new users, content-based features for new items, and transfer learning for new platforms."}, {"question": "A candidate spends 10 minutes asking clarifying questions without synthesizing answers. What anti-pattern does this demonstrate?", "options": ["Jumping to the model", "Asking too many questions", "Ignoring non-functional requirements", "No scope"], "correct": 1, "explanation": "Asking too many questions without synthesis wastes time and turns the interview into an interrogation. The fix is to ask 5-6 high-impact questions, then summarize your understanding of the problem and constraints before transitioning into design."}]'></div>

<div class="flashcard-deck" data-deck-id="requirements-and-scope" data-cards='[
  {"front": "Why is requirements clarification the most important step in ML system design?", "back": "It determines whether you solve the right problem -- every answer constrains downstream design choices and prevents solving the wrong problem perfectly."},
  {"front": "What is the difference between functional and non-functional requirements?", "back": "Functional requirements describe what the system does (task type, I/O, objective); non-functional requirements describe how it behaves (latency, scale, cost, privacy)."},
  {"front": "How do you estimate peak QPS from monthly active users?", "back": "Daily requests = MAU x requests/user/day. Average QPS = daily requests / 86,400. Peak QPS = 3-5x average QPS."},
  {"front": "What are the three variants of the cold-start problem?", "back": "New users (no history), new items (no engagement signals), and new platform (no data at all)."},
  {"front": "What are the five anti-patterns in requirements clarification?", "back": "Jumping to the model, asking too many questions, ignoring non-functional requirements, no scope, and treating requirements as a checklist."},
  {"front": "How should you use the 10 clarifying questions template in an interview?", "back": "Pick 5-6 relevant questions, ask them naturally woven into conversation, write down answers visibly, and flag assumptions."}
]'></div>
