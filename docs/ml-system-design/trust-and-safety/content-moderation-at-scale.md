---
title: "Content Moderation at Scale"
tags:
  - ml-system-design
  - trust-safety
  - content-moderation
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Content Moderation at Scale

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Spam and Abuse Detection](spam-and-abuse-detection.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Content moderation at scale means reviewing 1 billion posts per day for violence, nudity, hate speech, and misinformation — far too many for humans alone. The system uses ML to automatically remove clear violations instantly, queue borderline cases for human review, and prioritize the most severe content so reviewers see the worst things first. The hardest challenge is that policy interpretation requires cultural and linguistic context that varies across 100+ languages and regions, making a one-size-fits-all classifier impossible.

## Problem Statement

Design a content moderation system for a platform with 1B+ daily posts (Meta, YouTube, TikTok scale) that handles multi-modal content (text, images, video, audio) across 100+ languages, enforces nuanced policies, prioritizes by severity, and incorporates human review — all while processing billions of items per day.

---

## Requirements

### Functional

| Requirement | Description |
|---|---|
| Multi-modal moderation | Text, images, video, audio, live streams |
| Policy enforcement | 30+ policy categories with nuanced rules |
| Proactive detection | Catch violations before user reports |
| Reactive handling | Process user reports with priority |
| Appeals | Allow users to appeal moderation decisions |
| Transparency | Publish enforcement reports |

### Non-Functional

| Requirement | Target |
|---|---|
| Throughput | Billions of items/day |
| Latency (proactive) | <1 minute for high-severity content |
| Latency (reactive) | <1 hour for reported content |
| Coverage | 100+ languages |
| Accuracy | >95% precision, >90% recall per policy |
| Availability | 99.99% |

---

## Content Moderation Taxonomy

### Policy Categories

| Category | Examples | Severity | Modality |
|---|---|---|---|
| CSAM | Child exploitation material | Critical | Image, video |
| Terrorism | Terrorist propaganda, recruitment | Critical | All |
| Violence | Graphic violence, threats | High | Image, video, text |
| Hate speech | Slurs, dehumanization | High | Text, image |
| Harassment | Bullying, doxxing | Medium | Text |
| Spam | Repetitive, misleading | Low | Text, image |
| Nudity | Adult content | Medium | Image, video |
| Misinformation | False health claims | Medium-High | Text, image, video |
| Self-harm | Suicide promotion | High | All |

---

## High-Level Architecture

```mermaid
graph TB
    subgraph "Content Ingestion"
        POST[New Content]
        REPORT[User Report]
        LIVE[Live Stream]
    end

    subgraph "Pre-Processing"
        EXTRACT[Content Extraction]
        HASH[Perceptual Hashing]
        METADATA[Metadata Extraction]
    end

    subgraph "ML Classifiers"
        TEXT_CLS[Text Classifier]
        IMAGE_CLS[Image Classifier]
        VIDEO_CLS[Video Classifier]
        AUDIO_CLS[Audio Classifier]
        MULTI_CLS[Multi-Modal Fusion]
    end

    subgraph "Priority & Routing"
        SEVERITY[Severity Scorer]
        QUEUE[Review Queue]
        AUTO_ACTION[Auto-Action Engine]
    end

    subgraph "Human Review"
        REVIEWER[Content Reviewer]
        QA[QA System]
        ESCALATION[Escalation]
    end

    subgraph "Actions"
        REMOVE[Remove Content]
        LABEL[Label/Warning]
        REDUCE[Reduce Distribution]
        ALLOW[Allow]
        APPEAL[Appeals Process]
    end

    subgraph "Feedback"
        REVIEWER_LABEL[Reviewer Labels]
        APPEAL_OUTCOME[Appeal Outcomes]
        MODEL_RETRAIN[Model Retraining]
    end

    POST --> EXTRACT
    REPORT --> SEVERITY
    LIVE --> EXTRACT

    EXTRACT --> HASH
    EXTRACT --> METADATA
    HASH --> TEXT_CLS
    HASH --> IMAGE_CLS
    METADATA --> VIDEO_CLS
    METADATA --> AUDIO_CLS

    TEXT_CLS --> MULTI_CLS
    IMAGE_CLS --> MULTI_CLS
    VIDEO_CLS --> MULTI_CLS
    AUDIO_CLS --> MULTI_CLS

    MULTI_CLS --> SEVERITY
    SEVERITY --> AUTO_ACTION
    SEVERITY --> QUEUE

    QUEUE --> REVIEWER
    REVIEWER --> QA
    REVIEWER --> ESCALATION

    AUTO_ACTION --> REMOVE
    AUTO_ACTION --> LABEL
    AUTO_ACTION --> REDUCE
    AUTO_ACTION --> ALLOW

    REVIEWER --> REMOVE
    REVIEWER --> ALLOW

    REMOVE --> APPEAL
    ALLOW --> APPEAL

    REVIEWER_LABEL --> MODEL_RETRAIN
    APPEAL_OUTCOME --> MODEL_RETRAIN

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Multi-Modal Moderation

### Text Moderation

| Technique | Use Case | Strengths |
|---|---|---|
| Keyword matching | Known slurs, explicit terms | Fast, high precision |
| Regex patterns | Phone numbers, URLs, doxxing | Flexible |
| BERT/RoBERTa classifier | Context-dependent hate speech | Understands context |
| LLM-based | Nuanced policy enforcement | Handles edge cases |
| Toxicity scoring | Continuous severity score | Granular control |

### Image Moderation

| Technique | Use Case |
|---|---|
| Perceptual hashing (PDQ) | Known violating images (CSAM, terrorism) |
| Object detection | Weapons, drugs, explicit content |
| Scene classification | Graphic violence, nudity |
| OCR + text moderation | Text embedded in images |
| NSFW classifier | Nudity detection |
| OCR + image fusion | Memes with hateful text |

### Video Moderation

| Technique | Description |
|---|---|
| Keyframe extraction | Sample frames at scene changes |
| Frame-level classification | Apply image models to keyframes |
| Audio extraction | Separate audio track for speech analysis |
| Temporal reasoning | Detect escalating violence over time |
| ASR + text | Transcribe speech, apply text moderation |
| Live stream sampling | Real-time frame sampling for live content |

### Audio Moderation

| Technique | Description |
|---|---|
| Speech-to-text | Transcribe audio content |
| Speaker diarization | Identify individual speakers |
| Music classification | Detect copyrighted music |
| Tone analysis | Aggressive, threatening speech patterns |
| Audio fingerprinting | Known violating audio clips |

---

## Severity and Urgency Prioritization

### Priority Matrix

```mermaid
graph TB
    subgraph "Severity Levels"
        P0["P0 - Critical: CSAM, Terrorism, Imminent Violence"]
        P1["P1 - High: Hate Speech, Graphic Violence, Self-Harm"]
        P2["P2 - Medium: Harassment, Nudity, Misinformation"]
        P3["P3 - Low: Spam, Mild Policy Violations"]
    end

    subgraph "Response"
        AUTO["Auto-Remove &lt; 1 min"]
        FAST["Human Review &lt; 1 hour"]
        NORMAL["Human Review &lt; 24 hours"]
        BATCH[Batch Review Weekly]
    end

    P0 --> AUTO
    P1 --> FAST
    P2 --> NORMAL
    P3 --> BATCH

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Routing Logic

| Factor | Impact on Priority |
|---|---|
| Content severity | Higher severity → faster review |
| Viral velocity | Rapidly spreading → higher priority |
| Reporter credibility | Trusted flaggers → higher priority |
| User history | Repeat offenders → higher priority |
| Geographic context | Conflict zones → higher priority |
| Content age | Newer content → higher priority (proactive) |

---

## Multi-Language Moderation

### Challenges

| Challenge | Description |
|---|---|
| Low-resource languages | Limited training data for 80+ languages |
| Code-switching | Users mix languages in single posts |
| Cultural context | Same words offensive in one culture, not another |
| Transliteration | Hate speech written in different scripts |
| Slang evolution | New slang terms emerge constantly |

### Solutions

| Approach | Description |
|---|---|
| Multilingual models | XLM-R, mBERT for cross-lingual transfer |
| Translation pipeline | Translate to high-resource language, then classify |
| Language-specific models | Fine-tuned models for top 20 languages |
| Active learning | Prioritize labeling for low-resource languages |
| Community reviewers | Native speakers for each language |

### Language Coverage Strategy

| Tier | Languages | Approach |
|---|---|---|
| Tier 1 | English, Spanish, Hindi, Arabic, Portuguese | Dedicated models, highest accuracy |
| Tier 2 | 20 high-resource languages | Fine-tuned multilingual models |
| Tier 3 | 80+ low-resource languages | Translation + multilingual fallback |

---

## LLM-Powered Moderation

### Use Cases

| Use Case | Description |
|---|---|
| Edge case classification | Nuanced cases where classifiers are uncertain |
| Policy interpretation | Apply complex policy rules to content |
| Context understanding | Sarcasm, satire, counter-speech |
| Explanation generation | Generate human-readable explanations |
| Policy gap detection | Identify new violation patterns |

### LLM Integration Architecture

```mermaid
graph LR
    CONTENT[Content] --> ML[ML Classifiers]
    ML --> CONFIDENCE{Confidence?}
    CONFIDENCE -->|High| ACTION[Auto-Action]
    CONFIDENCE -->|Low| LLM[LLM Review]
    LLM --> DECISION[Decision + Explanation]
    DECISION --> ACTION
    LLM --> NEW_POLICY[Policy Gap Alert]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### LLM vs. Traditional ML Trade-offs

| Factor | Traditional ML | LLM |
|---|---|---|
| Latency | 10-50ms | 500ms-2s |
| Cost | $0.0001/item | $0.01-0.10/item |
| Nuance | Limited | High |
| Consistency | High | Variable |
| Explainability | Limited | Rich |
| Best for | High-volume, clear-cut cases | Edge cases, nuanced policies |

---

## Human-in-the-Loop

### Reviewer Pipeline

```mermaid
graph TB
    QUEUE[Review Queue] --> ASSIGN[Assignment Engine]
    ASSIGN --> REVIEWER1[Reviewer - L1]
    ASSIGN --> REVIEWER2[Reviewer - L2 Specialist]
    ASSIGN --> REVIEWER3[Reviewer - L3 Policy Expert]

    REVIEWER1 --> QA_CHECK{QA Sampling}
    QA_CHECK -->|Pass| DONE[Decision Finalized]
    QA_CHECK -->|Fail| REASSIGN[Reassign to L2]

    REVIEWER2 --> ESCALATION_CHECK{Escalation Needed?}
    ESCALATION_CHECK -->|No| DONE
    ESCALATION_CHECK -->|Yes| REVIEWER3

    REVIEWER3 --> DONE

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Reviewer Well-Being

| Measure | Description |
|---|---|
| Content blurring | Blur images/videos until reviewer clicks to reveal |
| Time limits | Max 4 hours of graphic content per shift |
| Rotation | Rotate between content types |
| Mental health support | On-site counselors, wellness programs |
| Exposure limits | Cap number of graphic items per session |
| Audio muting | Default mute for violent/disturbing audio |

### Quality Assurance

| QA Method | Description |
|---|---|
| Gold standard sets | Known-correct items for calibration |
| Inter-reviewer agreement | Measure consistency across reviewers |
| Blind re-review | Random items re-reviewed by different reviewer |
| Appeal-based QA | Appeals surface reviewer errors |
| ML-human agreement | Flag when ML and human disagree |

---

## Proactive vs. Reactive Moderation

### Proactive Detection

| Strategy | Description |
|---|---|
| Hash matching | Known violating content (PhotoDNA, PDQ) |
| Classifier scanning | ML models on all new content |
| Trending analysis | Monitor viral content for violations |
| Repeat offender monitoring | Watch accounts with prior violations |
| Network analysis | Detect coordinated campaigns |

### Reactive Detection

| Signal | Description |
|---|---|
| User reports | Reports from community members |
| Trusted flaggers | NGO, law enforcement reports |
| Keyword monitoring | Trending harmful keywords |
| External signals | News events, known campaigns |

### Balancing Proactive and Reactive

| Factor | Proactive | Reactive |
|---|---|---|
| Coverage | All content | Reported content |
| Latency | Faster (pre-publication) | Slower (post-publication) |
| Cost | Higher (compute) | Higher (human review) |
| Bias risk | May over-censor | May miss unreported content |
| Best for | High-severity, clear violations | Nuanced, context-dependent |

---

## Appeals and Fairness

### Appeals Process

```mermaid
graph TB
    USER[User Appeals] --> GROUND_TRUTH[Appeal Review]
    GROUND_TRUTH --> UPHOLD[Uphold Decision]
    GROUND_TRUTH --> REVERSE[Reverse Decision]

    REVERSE --> RESTORE[Restore Content]
    REVERSE --> REINSTATE[Reinstate Account]
    REVERSE --> RETRAIN[Feed to Model Training]

    UPHOLD --> USER_NOTIFY[Notify User]
    REVERSE --> USER_NOTIFY

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Fairness Considerations

| Concern | Mitigation |
|---|---|
| Language bias | Per-language accuracy monitoring |
| Cultural bias | Diverse reviewer teams, cultural context |
| Political bias | Transparent policies, external audits |
| Demographic bias | Fairness metrics across user demographics |
| Power user bias | Same rules for all users, regardless of follower count |

---

## Scale Challenges

### Scale Numbers

| Metric | Scale |
|---|---|
| Daily content items | 1B+ |
| Content types | Text, image, video, audio, live |
| Languages | 100+ |
| Policies | 30+ categories |
| ML models | 50+ specialized models |
| Human reviewers | 10,000+ globally |
| Decisions per day | 100M+ |

### Infrastructure

| Component | Technology |
|---|---|
| Content ingestion | Kafka, distributed queues |
| ML inference | GPU clusters, model serving (Triton) |
| Hash matching | Distributed hash tables (PDQ) |
| Storage | Object storage (S3), databases |
| Review platform | Custom web application |
| Monitoring | Real-time dashboards, alerting |

---

## Interview Tips

### What Interviewers Look For

| Dimension | Strong Answer Includes |
|---|---|
| Multi-modal | How to handle text, image, video, audio separately and together |
| Policy translation | Turning human policies into ML objectives |
| Scale | Billions of items, distributed processing |
| Human-in-the-loop | Reviewer pipeline, QA, well-being |
| Fairness | Appeals, bias monitoring, transparency |
| Proactive vs. reactive | Balance automated and user-driven moderation |

### Common Follow-Up Questions

1. **"How do you handle a new policy (e.g., COVID misinformation)?"**

   Rapid data labeling, few-shot or LLM-based classification, gradual ML model training, human review for edge cases during ramp-up.

2. **"How do you moderate live streams?"**

   Real-time frame sampling, audio stream analysis, delayed broadcast option, viewer reporting, automatic stream termination for critical violations.

3. **"How do you handle satire and counter-speech?"**

   Context window (surrounding content), user intent signals, LLM-based nuance detection, cultural context, higher threshold for action.

4. **"How do you ensure consistency across reviewers?"**

   Gold standard sets, regular calibration sessions, inter-rater agreement metrics, clear decision trees, appeal-based error detection.

### Key Metrics

| Metric | Definition | Target |
|---|---|---|
| Prevalence | % of content views that are violating | <0.1% |
| Precision | % of removed content that was truly violating | >95% |
| Recall | % of violating content that was caught | >90% |
| Time to action | Avg time from post to moderation decision | <1 min (P0), <1 hr (P1) |
| Appeal overturn rate | % of appeals that reverse decision | <5% (lower is better) |
| Reviewer agreement | Inter-rater reliability (Cohen's kappa) | >0.8 |

---

## Summary

Content moderation at scale requires: (1) multi-modal classifiers specialized per content type and policy, (2) severity-based prioritization routing critical content for immediate action, (3) LLMs for nuanced edge cases where traditional ML falls short, (4) a human review pipeline with quality assurance and reviewer well-being measures, (5) multi-language support through multilingual models and translation, and (6) an appeals process feeding back into model improvement. The central design tension is between coverage (moderating everything) and accuracy (getting decisions right) — resolve this with a tiered system that auto-handles clear cases and routes uncertain ones to humans.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is severity-based prioritization essential for content moderation at scale?", "options": ["All content should be reviewed immediately", "With billions of items per day, routing P0 critical content (CSAM, terrorism) for immediate auto-action while batching P3 low-severity content for weekly review ensures the most harmful content is addressed first", "Severity scoring is only needed for user reports", "All content categories have equal severity"], "correct": 1, "explanation": "A platform processing billions of items daily cannot give all content equal review attention. Severity-based routing ensures CSAM and terrorist content are auto-removed within minutes (P0), hate speech gets human review within an hour (P1), and spam gets batch processing (P3), maximizing harm prevention with finite review resources."}, {"question": "What is the role of LLMs in content moderation beyond traditional ML classifiers?", "options": ["LLMs should replace all traditional classifiers", "LLMs handle nuanced edge cases where traditional ML is uncertain, including sarcasm, satire, counter-speech detection, and policy interpretation for complex violations", "LLMs are only useful for text moderation", "LLMs are too expensive for any production moderation use"], "correct": 1, "explanation": "Traditional ML classifiers struggle with context-dependent content like sarcasm, satire, and counter-speech. LLMs excel at understanding nuance and applying complex policy rules. The production pattern routes high-confidence cases to fast classifiers and uncertain cases to LLMs for more accurate adjudication."}, {"question": "How does multi-language moderation handle low-resource languages with limited training data?", "options": ["Only moderate content in English", "Use a tiered approach with dedicated models for top 20 languages, multilingual models (XLM-R) for medium-resource languages, and translation pipeline plus multilingual fallback for 80+ low-resource languages", "Skip moderation for low-resource languages", "Use the same English model for all languages"], "correct": 1, "explanation": "A tiered strategy balances quality and coverage. Tier 1 languages get dedicated high-accuracy models. Tier 2 uses fine-tuned multilingual models with cross-lingual transfer. Tier 3 translates to a high-resource language for classification. Community reviewers who are native speakers handle edge cases across all tiers."}, {"question": "What measures are essential for content reviewer well-being?", "options": ["No special measures are needed", "Content blurring until click-to-reveal, maximum 4 hours of graphic content per shift, rotation between content types, and access to mental health support", "Only limiting daily hours of work", "Providing higher salaries for difficult content"], "correct": 1, "explanation": "Content reviewers are exposed to traumatic material daily. Essential protections include blurring graphic content until reviewers choose to reveal it, strict time limits on graphic content exposure, rotation between content types to prevent cumulative trauma, on-site counselors, and wellness programs."}, {"question": "What is the central design tension in content moderation systems?", "options": ["Speed vs. cost", "Coverage (moderating everything) vs. accuracy (getting decisions right), resolved with a tiered system that auto-handles clear cases and routes uncertain ones to humans", "Automation vs. human review", "Text vs. image moderation"], "correct": 1, "explanation": "Moderating all content with maximum accuracy is computationally and economically infeasible. The tiered approach resolves this: high-confidence cases are auto-moderated (high coverage, high accuracy), uncertain cases are routed to human review (maintains accuracy), and the boundary between them is continuously tuned based on error analysis."}]'></div>

<div class="flashcard-deck" data-deck-id="content-moderation-at-scale" data-cards='[{"front": "What is the three-tier moderation pipeline for content at scale?", "back": "Tier 1: ML auto-remove for clear violations (99%+ precision). Tier 2: ML flag for human review (borderline content). Tier 3: Human reviewers handle flagged content and appeals. Prioritization ensures severe content is reviewed first."}, {"front": "How does content moderation handle 100+ languages and regions?", "back": "Multilingual models (XLM-R, mBERT) provide base understanding, but cultural context requires region-specific fine-tuning. Localized classifiers and human reviewers with cultural expertise handle nuanced cases."}, {"front": "What is the biggest challenge in ML-based content moderation?", "back": "Balancing precision and recall: false positives censor legitimate content (harming free speech), while false negatives allow harmful content through (harming user safety). The cost of each error type varies by content category."}, {"front": "How does the system prioritize content for human review?", "back": "A severity scoring model ranks flagged content by harm potential (violence > spam), virality (highly viewed content gets priority), and user appeal rate. The most impactful content is reviewed first."}, {"front": "What is the role of adversarial testing in content moderation?", "back": "Red teams continuously probe the moderation system with adversarial examples to find blind spots. These examples are added to training data to improve model robustness against policy-violating content."}, {"front": "How does content moderation handle emerging threats and new attack patterns?", "back": "A combination of rapid retraining cycles (daily for high-priority categories), rule-based catch-all patterns for known evasion techniques, and human-in-the-loop for novel threat identification."}, {"front": "What is the appeal workflow for content moderation decisions?", "back": "Users can appeal removal decisions. Appeals go to a different set of human reviewers (not the original system) for fresh evaluation. Successful appeals trigger model retraining to reduce similar false positives."}]'></div>
