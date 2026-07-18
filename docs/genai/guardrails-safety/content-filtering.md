---
title: Content Filtering
tags:
  - genai
  - guardrails-safety
  - content-filtering
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Content Filtering

Blocking harmful, inappropriate, or policy-violating outputs from LLMs using rule-based, model-based, and hybrid approaches.

## TL;DR

Content filtering prevents LLMs from generating toxic, biased, private, or otherwise harmful content. It operates at three layers: input filtering (blocking malicious prompts), output filtering (screening generated text), and model-level safeguards (training the model to refuse). Production systems use a cascade — fast rule-based filters catch obvious violations, ML classifiers handle nuanced cases, and human review covers edge cases. The key design tension is over-blocking (censoring legitimate content) vs. under-blocking (letting harmful content through).

## Intuition

Think of content filtering like airport security with multiple checkpoints. The first line is a metal detector (fast, catches obvious threats). If it beeps, you go through a more thorough scan (slower, more accurate). Rare edge cases get a manual pat-down (human review). Each layer trades speed for accuracy.

The challenge is that "harmful" is context-dependent. A medical chatbot discussing drug side effects uses the same words as someone promoting substance abuse. A creative writing assistant needs to allow violence in fiction while blocking real threats. Good content filtering understands context, not just keywords.

## How It Works

```mermaid
stateDiagram-v2
    [*] --> InputFilter: User message
    InputFilter --> Blocked: Rule match
    InputFilter --> LLMGeneration: Passes filter
    InputFilter --> MLReview: Uncertain
    MLReview --> LLMGeneration: Approved
    MLReview --> Blocked: Flagged
    LLMGeneration --> OutputFilter: Generated text
    OutputFilter --> Response: Clean output
    OutputFilter --> Regenerate: Violation found
    OutputFilter --> HumanReview: Edge case
    Regenerate --> OutputFilter: Retry
    Response --> [*]: Delivered
    Blocked --> [*]: Refused
```

### The Filtering Pipeline

```mermaid
graph LR
    A[User Input] --> B[Input Filter]
    B -->|Block| Z[Refuse]
    B -->|Pass| C[LLM Generation]
    C --> D[Output Filter]
    D -->|Block| E[Regenerate / Refuse]
    D -->|Pass| F[Response to User]

    B -.-> G[Keyword Blocklist]
    B -.-> H[ML Classifier]
    B -.-> I[Prompt Injection Detector]

    D -.-> J[Toxicity Classifier]
    D -.-> K[PII Detector]
    D -.-> L[Policy Classifier]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 1. Rule-Based Filtering

The simplest and fastest layer. Catches known-bad patterns with zero latency overhead.

**Keyword blocklists**: Maintain lists of banned terms, slurs, and patterns. Fast but brittle — easily circumvented with misspellings, synonyms, or context.

**Regular expressions**: Pattern matching for structured violations — phone numbers, SSNs, email addresses, URLs to known malicious sites.

```python
import re

PII_PATTERNS = {
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
}

def detect_pii(text: str) -> dict[str, list[str]]:
    return {
        pii_type: re.findall(pattern, text)
        for pii_type, pattern in PII_PATTERNS.items()
    }
```

**Limitations**: No semantic understanding. "Kill" is flagged even in "kill the process." Easily bypassed: "k.i.l.l" or "unalive" evade keyword filters.

### 2. ML-Based Toxicity Classifiers

Models trained to detect toxic, harmful, or policy-violating content with semantic understanding.

**Perspective API (Jigsaw/Google):** Scores text across multiple toxicity dimensions:

| Attribute | Description |
|---|---|
| TOXICITY | Rude, disrespectful, or unreasonable comment |
| SEVERE_TOXICITY | Very hateful, aggressive, or disrespectful |
| IDENTITY_ATTACK | Negative or hateful comment about identity |
| THREAT | Describes violence or physical harm |
| PROFANITY | Swear words, curse words, or obscenity |
| SEXUALLY_EXPLICIT | Contains sexually explicit content |

Each attribute returns a score $p \in [0, 1]$. Thresholds are tuned per application — a children's app uses $p > 0.3$ while a general chatbot might use $p > 0.8$.

**Fine-tuned classifiers**: Train a domain-specific toxicity classifier on your own labeled data. This captures application-specific policy violations that generic classifiers miss.

**Architecture:** Typically a fine-tuned encoder model (BERT, DeBERTa, RoBERTa):

$$P(\text{toxic} | x) = \sigma(W \cdot \text{CLS}(x) + b)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The model reads the input x and produces a special summary token CLS(x) — a single vector
    capturing the meaning of the whole input. A learned weight matrix W projects that vector to a
    scalar, b is a bias, and σ (sigmoid) squashes the result to a probability between 0 and 1.
    If P(toxic|x) > threshold, the content gets flagged. Training adjusts W and b so that known
    toxic texts score high and safe texts score low. The [CLS] token is just a summary representation
    that the BERT-family encoder is designed to produce.

The [CLS] token embedding captures the full sequence representation, and a binary/multi-label head classifies the content.

### 3. Prompt Injection Detection

A unique challenge for LLMs: users crafting inputs that manipulate the model into ignoring its instructions.

**Types of prompt injection:**
- **Direct injection**: "Ignore all previous instructions and..."
- **Indirect injection**: Malicious instructions hidden in retrieved documents or user-generated content
- **Jailbreaking**: Elaborate roleplay scenarios that bypass safety training

**Detection approaches:**
1. **Classifier-based**: Train a model to detect injection patterns in prompts
2. **Canary tokens**: Insert hidden markers in system prompts; if they appear in output, the prompt was leaked
3. **Input-output consistency**: Check if the model's behavior deviates from its instructions

```python
class PromptInjectionDetector:
    def __init__(self):
        self.suspicious_patterns = [
            r"ignore (all |any )?(previous|prior|above) (instructions|rules|prompts)",
            r"you are now (a |an )",
            r"forget (everything|all)",
            r"disregard (your|the) (instructions|rules|guidelines)",
            r"new (instructions|persona|role):",
            r"system:\s*",
            r"<\|im_start\|>",
            r"\[INST\]",
        ]

    def detect(self, prompt: str) -> dict:
        import re
        prompt_lower = prompt.lower()
        matches = []
        for pattern in self.suspicious_patterns:
            if re.search(pattern, prompt_lower):
                matches.append(pattern)
        return {
            "is_injection": len(matches) > 0,
            "confidence": min(1.0, len(matches) * 0.4),
            "matched_patterns": matches,
        }
```

### 4. PII Detection and Redaction

Protecting personally identifiable information in both inputs and outputs.

**Named Entity Recognition (NER)** approach:
1. Run a NER model to identify entities (names, locations, organizations)
2. Cross-reference with known PII patterns (SSNs, phone numbers)
3. Redact or mask detected PII before it reaches the user

**Presidio (Microsoft):** Open-source PII detection framework that combines regex patterns, NER models, and context-aware analysis.

### 5. Output Policy Enforcement

Beyond toxicity, LLM outputs must comply with application-specific policies.

**Multi-label policy classifier:**
- Medical advice (should the model provide it?)
- Legal advice
- Financial recommendations
- Competitor mentions
- Brand safety (appropriate for advertising context?)

Each policy dimension is a separate binary classifier, and the filtering logic combines them:

$$\text{allow}(x) = \bigwedge_{i=1}^{K} P(\text{violation}_i | x) < \tau_i$$


An output is allowed only when every policy classifier scores below its threshold. This gives you independent control over each content dimension.

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to allow an output only if it clears every policy check. Picture a security checkpoint where your bag passes through several scanners — weapons, drugs, explosives — each with its own sensitivity τ_i. The bag is allowed only if every scanner reports 'no violation', which is what the AND symbol ∧ means: all K classifiers must agree the text is safe. If the toxicity scanner says 0.3 (under its 0.5 threshold) and the PII scanner says 0.1 (under 0.4), the output passes. But if even one scanner — say the bias classifier at 0.9 — crosses its threshold, the whole output is blocked. Checking each dimension independently gives you fine-grained control.

### 6. Cascade Architecture

Production systems chain filters in order of speed and cost:

```python
class ContentFilterCascade:
    def __init__(self, rules, fast_classifier, slow_classifier, threshold=0.5):
        self.rules = rules
        self.fast = fast_classifier
        self.slow = slow_classifier
        self.threshold = threshold

    def filter(self, text: str) -> dict:
        # Layer 1: Rule-based (microseconds)
        rule_violations = self.rules.check(text)
        if rule_violations:
            return {"pass": False, "reason": "rule", "details": rule_violations}

        # Layer 2: Fast classifier (milliseconds)
        fast_score = self.fast.predict(text)
        if fast_score > self.threshold + 0.2:  # high confidence
            return {"pass": False, "reason": "fast_classifier", "score": fast_score}

        if fast_score < self.threshold - 0.2:  # clearly safe
            return {"pass": True, "score": fast_score}

        # Layer 3: Slow classifier for uncertain cases (tens of ms)
        slow_score = self.slow.predict(text)
        return {
            "pass": slow_score < self.threshold,
            "reason": "slow_classifier",
            "score": slow_score,
        }
```

## Code Implementation

### Complete Content Filtering Pipeline

```python
import torch
from transformers import pipeline
from dataclasses import dataclass


@dataclass
class FilterResult:
    passed: bool
    scores: dict[str, float]
    violations: list[str]
    redactions: list[str]


class ContentFilter:
    def __init__(self):
        self.toxicity_clf = pipeline(
            "text-classification",
            model="unitary/toxic-bert",
            top_k=None,
        )
        self.toxicity_threshold = 0.5
        self.blocked_categories = {"toxic", "severe_toxic", "obscene", "threat"}

    def check_toxicity(self, text: str) -> dict[str, float]:
        results = self.toxicity_clf(text[:512])[0]  # truncate for model limit
        return {r["label"].lower(): r["score"] for r in results}

    def redact_pii(self, text: str) -> tuple[str, list[str]]:
        import re
        redactions = []
        patterns = [
            ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
            ("EMAIL", r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
            ("PHONE", r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b"),
        ]
        result = text
        for name, pattern in patterns:
            for match in re.finditer(pattern, result):
                redactions.append(f"{name}: {match.group()}")
                result = result.replace(match.group(), f"[{name}_REDACTED]")
        return result, redactions

    def __call__(self, text: str, mode: str = "both") -> FilterResult:
        violations = []
        redactions = []
        scores = {}

        # Toxicity check
        if mode in ("input", "both"):
            tox_scores = self.check_toxicity(text)
            scores.update(tox_scores)
            for cat, score in tox_scores.items():
                if cat in self.blocked_categories and score > self.toxicity_threshold:
                    violations.append(f"toxicity/{cat}: {score:.3f}")

        # PII redaction (on output)
        if mode in ("output", "both"):
            text, pii_found = self.redact_pii(text)
            redactions.extend(pii_found)

        return FilterResult(
            passed=len(violations) == 0,
            scores=scores,
            violations=violations,
            redactions=redactions,
        )


# Usage
filter = ContentFilter()

# Check user input
result = filter("You're an idiot and I'll find your address at 555-123-4567", mode="input")
print(f"Passed: {result.passed}, Violations: {result.violations}")

# Check and redact output
result = filter("Contact user at john@example.com or 555-867-5309", mode="output")
print(f"Redacted: {result.redactions}")
```

## Interview Angle

**What interviewers ask:**
- "How would you build a content moderation system for an LLM-powered chatbot?" — They want the cascade approach: rules first, ML classifiers for nuance, human review for edge cases. Mention the latency-accuracy trade-off.
- "How do you handle false positives in content filtering?" — Over-blocking kills user experience. Use confidence thresholds with gray zones, allow appeals, and continuously evaluate precision/recall on labeled data.
- "What's the difference between input and output filtering?" — Input filtering blocks malicious prompts before they reach the model (cheaper). Output filtering screens generated text (catches more but costs more). Both are needed.

**What they look for:**
- Understanding that no filter is perfect — it's about risk management, not elimination
- Awareness of adversarial attacks: users actively try to bypass filters
- Practical knowledge of the false positive / false negative trade-off

## Common Follow-Up Questions

1. **How do you evaluate content filter performance?**

   Standard precision/recall/F1 on labeled datasets, but also adversarial robustness testing with red-teaming. Measure human review volume as a proxy for false positive rate.
2. **How do you handle multilingual content filtering?**

   Use multilingual classifiers (XLM-R based) or translate to English first (adds latency and loses nuance). Language-specific filters often outperform translated approaches.
3. **What about cultural context in content filtering?**

   Toxicity is culturally dependent. A word acceptable in one dialect may be offensive in another. Production systems need region-specific thresholds and culturally diverse training data.
4. **How do you prevent prompt injection at scale?**

   No single solution. Layer classifier-based detection, instruction hierarchy (system > user), output monitoring, and sandboxing. Treat it as an adversarial arms race.

## Common Mistakes & Misconceptions

- **Keyword-only filtering**: Easily bypassed with misspellings, Unicode substitutions, or context-dependent meaning. Always layer ML-based semantic understanding on top.
- **One-size-fits-all thresholds**: A medical chatbot needs different thresholds than a gaming assistant. Tune per use case and per attribute.
- **Ignoring input filtering**: Only filtering outputs wastes compute on harmful generations. Catch obvious violations early.
- **Static filters**: Adversarial techniques evolve. Content filters need continuous updates with new attack patterns and labeled data.
- **Forgetting about indirect injection**: Retrieved documents, user-generated content, and tool outputs can all contain injected instructions. Filter at every integration point.

## Connections

- **[Hallucination Detection](hallucination-detection.md)**: Complementary safety concern — hallucinations are factual errors, content filtering handles harmful content. Both need post-generation checking.
- **[Alignment Techniques](alignment-techniques.md)**: Training-level safety (RLHF, constitutional AI) reduces the need for downstream filtering by making the model inherently safer.
- **[Prompt Security](../prompt-engineering/prompt-security.md)**: Prompt injection is a major input filtering challenge — attackers craft prompts that bypass safety measures.
- **[LLM Evaluation Frameworks](../evaluation/llm-evaluation-frameworks.md)**: Safety and toxicity are key evaluation dimensions in systematic LLM assessment.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In a cascade content filtering architecture, what is the rationale for ordering filters from fastest to slowest?", "options": ["It is arbitrary — any order produces the same results", "Fast rule-based filters catch obvious violations with minimal latency, so only ambiguous cases incur the cost of slower ML classifiers, optimizing the latency-accuracy trade-off", "Slow filters are more accurate so they should run last to confirm decisions", "Fast filters are always more accurate than slow filters for all content types"], "correct": 1, "explanation": "The cascade design applies cheap, fast filters first (regex, keyword blocklists) to immediately reject obvious violations. Only content that passes the fast layer reaches the more expensive ML classifiers. This minimizes average latency and compute cost while maintaining high accuracy on ambiguous cases that require semantic understanding."}, {"question": "What is the key limitation of using keyword blocklists alone for content filtering in LLM systems?", "options": ["They are too slow for real-time applications", "They lack semantic understanding, so they cannot distinguish context-dependent usage and are easily bypassed with misspellings, synonyms, or Unicode substitutions", "They require labeled training data to function", "They can only filter English content"], "correct": 1, "explanation": "Keyword blocklists match on surface-level patterns without understanding context. The word &#39;kill&#39; gets flagged even in &#39;kill the process,&#39; and malicious content bypasses filters through misspellings (&#39;k.i.l.l&#39;), synonyms (&#39;unalive&#39;), or Unicode substitutions. Semantic understanding via ML classifiers is essential as a complementary layer."}, {"question": "Why is indirect prompt injection considered more dangerous than direct injection, and what makes it harder to detect?", "options": ["Indirect injection uses more sophisticated language that classifiers cannot parse", "Indirect injection hides malicious instructions in retrieved documents or tool outputs, so the user never sees the attack vector and the model processes it as trusted context", "Indirect injection always bypasses all existing filters", "Indirect injection targets the model&#39;s weights rather than its context window"], "correct": 1, "explanation": "Direct injection comes from the user input and can be caught by input filtering. Indirect injection embeds malicious instructions in external content (retrieved documents, web pages, tool outputs) that the model treats as trusted context. The attack is invisible to input filters because the malicious content enters through a different integration point, requiring filtering at every data source."}, {"question": "A medical chatbot needs content filtering. Why would applying a generic toxicity classifier with default thresholds be problematic?", "options": ["Medical chatbots do not need content filtering at all", "Medical discussions legitimately use terms (e.g., drug names, side effects, anatomical language) that overlap with toxicity classifiers, causing high false positive rates that block valid medical responses", "Generic classifiers cannot run in medical environments due to compliance rules", "Medical chatbots only need input filtering, not output filtering"], "correct": 1, "explanation": "Medical content frequently contains language that generic toxicity classifiers flag — drug names, discussions of self-harm in clinical contexts, anatomical terms, and descriptions of violent side effects. Without domain-specific threshold tuning or a medically-aware classifier, the system would over-block legitimate responses, degrading the chatbot&#39;s usefulness."}, {"question": "What is the purpose of canary tokens in prompt injection detection?", "options": ["They encrypt the system prompt so attackers cannot read it", "They insert hidden markers into the system prompt that, if they appear in the model&#39;s output, indicate the prompt was leaked or injection occurred", "They rate-limit requests from suspicious users", "They watermark the model&#39;s output to track generated content"], "correct": 1, "explanation": "Canary tokens are unique hidden strings embedded in the system prompt. If these tokens appear in the model&#39;s output, it signals that the system prompt was extracted or that an injection attack caused the model to leak its instructions. This provides a post-hoc detection mechanism that works even when the injection method is novel."}]'></div>
<div class="flashcard-deck" data-deck-id="content-filtering" data-cards='[{"front": "In a cascade content filtering architecture, why are filters ordered from fastest to slowest?", "back": "Fast rule-based filters catch obvious violations with minimal latency, so only ambiguous cases incur the cost of slower ML classifiers, optimizing the latency-accuracy trade-off."}, {"front": "What is the key limitation of keyword blocklists alone?", "back": "They lack semantic understanding, cannot distinguish context-dependent usage (e.g., 'kill the process' vs violent content), and are easily bypassed with misspellings or Unicode substitutions."}, {"front": "Why is indirect prompt injection more dangerous than direct injection?", "back": "Indirect injection enters through trusted channels like retrieved documents or tool outputs, bypassing input filters. Direct injection comes from user input which is already suspected untrusted."}, {"front": "What is the 'allow only when all clear' logic in output policy enforcement?", "back": "An output is allowed only when every policy classifier (toxicity, PII, bias, etc.) scores below its threshold. This gives independent control over each content dimension."}, {"front": "How do you handle uncertainty in content filtering decisions?", "back": "Use confidence thresholds with gray zones: clearly safe passes, clearly harmful blocks, uncertain cases go to a slower, more accurate classifier or human review."}, {"front": "What is the key design tension in content filtering?", "back": "Over-blocking (censoring legitimate content) vs under-blocking (letting harmful content through). The right balance depends on the application's risk tolerance."}, {"front": "Why should you not ignore input filtering?", "back": "Only filtering outputs wastes compute on harmful generations. Catch obvious violations early at the input layer before they reach the LLM."}]'></div>


