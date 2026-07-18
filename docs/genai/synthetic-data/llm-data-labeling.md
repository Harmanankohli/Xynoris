---
title: LLM Data Labeling
tags:
  - genai
  - synthetic-data
  - data-labeling
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# LLM Data Labeling

LLMs can label data 100-1000x cheaper than humans — but only for the right tasks.

## TL;DR

LLMs can label data at $0.001-0.01 per example vs. $1-5 for human annotators — a 100-1000x cost reduction. They excel at tasks with clear criteria (sentiment analysis, text classification, entity extraction) but struggle with subjective judgments, cultural nuance, and edge cases. Quality assurance relies on inter-annotator agreement, calibration against gold-standard datasets, and active learning to focus human effort on uncertain cases. Production pipelines cascade: LLM labels everything, humans review uncertain cases, and the feedback loop continuously improves the LLM annotator. The key insight is that LLMs are best used as force multipliers for human annotators, not replacements.

## Intuition

Imagine you have 100,000 customer support tickets that need to be categorized as "billing," "technical," or "general." Hiring humans to label all of them would cost $100,000-500,000 and take weeks. An LLM can label all 100,000 in hours for $100-1,000.

But the LLM will make mistakes. Maybe it confuses "technical billing issues" with "billing technical issues." Maybe it doesn't understand sarcasm. The solution isn't to use the LLM alone — it's to use the LLM for the easy 90% and save human effort for the hard 10%. This hybrid approach gets the best of both worlds: LLM speed and cost, human accuracy and judgment.

## How It Works

### When LLMs Are Good and Bad Annotators

```mermaid
graph TD
    A[Labeling Task] --> B{Clear Criteria?}
    B -->|Yes| C["LLM: Good"]
    B -->|No| D["LLM: Poor"]

    C --> C1[Sentiment Analysis]
    C --> C2[Topic Classification]
    C --> C3[Entity Extraction]
    C --> C4[Toxicity Detection]
    C --> C5[Translation Quality]

    D --> D1[Subjective Judgment]
    D --> D2[Cultural Nuance]
    D --> D3[Ambiguous Edge Cases]
    D --> D4[Domain Expertise]
    D --> D5[Multi-Step Reasoning]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Good task types (clear criteria):**
- Binary/multi-class classification with well-defined categories
- Named entity recognition (people, places, organizations)
- Sentiment analysis (positive/negative/neutral)
- Fact-checking against known sources
- Translation quality assessment (fluency, adequacy)

**Poor task types (subjective/nuanced):**
- Sarcasm and irony detection
- Humor quality assessment
- Cultural sensitivity evaluation
- Complex medical/legal reasoning
- Ethical judgment calls

### Cost Comparison

| Approach | Cost per Label | Speed | Quality | Scalability |
|---|---|---|---|---|
| Human expert | $3-10 | Slow | Highest | Limited |
| Human crowdworker | $1-5 | Medium | Variable | Medium |
| LLM (GPT-4 class) | $0.01-0.05 | Fast | High | Unlimited |
| LLM (open-source) | $0.001-0.01 | Fast | Good | Unlimited |
| Hybrid (LLM + human review) | $0.10-0.50 | Medium | High | High |

### LLM-as-Annotator Pipeline

```mermaid
graph LR
    A[Unlabeled Data] --> B[LLM Annotator]
    B --> C{Confidence?}
    C -->|High| D[Auto-Accept]
    C -->|Medium| E[Human Review]
    C -->|Low| F[Human Label]

    D --> G[Training Dataset]
    E --> G
    F --> G

    G -->|Feedback| B

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Prompt Design for Labeling

Effective labeling requires carefully designed prompts:

```python
LABELING_PROMPTS = {
    "sentiment": (
        "Classify the sentiment of the following text as positive, "
        "negative, or neutral. Respond with ONLY the label.\n\n"
        "Text: {text}\nLabel:"
    ),
    "topic": (
        "Classify the following text into one of these categories: "
        "{categories}. Respond with ONLY the category name.\n\n"
        "Text: {text}\nCategory:"
    ),
    "toxicity": (
        "Rate the toxicity of the following text on a scale of 1-5, "
        "where 1 is not toxic and 5 is extremely toxic. "
        "Respond with ONLY the number.\n\n"
        "Text: {text}\nRating:"
    ),
}
```

**Calibration techniques:**
- **Few-shot examples**: Include labeled examples in the prompt to guide the LLM
- **Chain-of-thought**: Ask the LLM to explain its reasoning before labeling
- **Confidence scoring**: Ask the LLM to rate its confidence in the label
- **Multiple samples**: Generate multiple labels and use majority voting

### Active Learning

Focus human annotation effort where it matters most — uncertain or boundary cases.

```python
class ActiveLearningPipeline:
    def __init__(self, llm_annotator, embedder):
        self.llm = llm_annotator
        self.embedder = embedder
        self.labeled = []
        self.unlabeled = []

    def select_uncertain(self, n: int) -> list[dict]:
        """Select the n most uncertain examples for human labeling."""
        scored = []
        for ex in self.unlabeled:
            # Get LLM confidence
            label, confidence = self.llm.label_with_confidence(ex)
            scored.append({**ex, "llm_label": label, "confidence": confidence})

        # Sort by confidence (lowest first)
        scored.sort(key=lambda x: x["confidence"])
        return scored[:n]

    def select_diverse(self, n: int) -> list[dict]:
        """Select n diverse examples to cover the data distribution."""
        embeddings = self.embedder.encode([ex["text"] for ex in self.unlabeled])
        # K-medoids or farthest-point sampling
        selected = self._farthest_point_sampling(embeddings, n)
        return [self.unlabeled[i] for i in selected]

    def iterate(self, human_budget: int):
        """One active learning iteration."""
        # Select uncertain + diverse examples for human review
        uncertain = self.select_uncertain(human_budget // 2)
        diverse = self.select_diverse(human_budget // 2)

        # Human labels these
        human_labeled = self._human_label(uncertain + diverse)

        # Add to labeled set
        self.labeled.extend(human_labeled)

        # Re-calibrate LLM on new human labels
        self._calibrate_llm(human_labeled)

        return human_labeled
```

### Hybrid Pipeline Architecture

```python
class HybridLabelingPipeline:
    def __init__(self, llm, confidence_threshold=0.8):
        self.llm = llm
        self.threshold = confidence_threshold
        self.stats = {"auto": 0, "review": 0, "human": 0}

    def label_batch(self, examples: list[dict]) -> list[dict]:
        results = []
        for ex in examples:
            label, confidence = self.llm.label_with_confidence(ex)

            if confidence >= self.threshold:
                # High confidence: auto-accept
                results.append({**ex, "label": label, "source": "llm"})
                self.stats["auto"] += 1
            elif confidence >= self.threshold - 0.2:
                # Medium confidence: queue for human review
                results.append({**ex, "label": label, "source": "review"})
                self.stats["review"] += 1
            else:
                # Low confidence: send to human
                results.append({**ex, "label": None, "source": "human"})
                self.stats["human"] += 1

        return results

    def get_efficiency(self) -> dict:
        total = sum(self.stats.values())
        return {
            "auto_rate": self.stats["auto"] / max(total, 1),
            "review_rate": self.stats["review"] / max(total, 1),
            "human_rate": self.stats["human"] / max(total, 1),
            "cost_reduction": 1 - (self.stats["human"] / max(total, 1)),
        }
```

### Quality Assurance

Measuring LLM annotation quality against human ground truth.

**Inter-annotator agreement:**

$$\kappa = \frac{P_o - P_e}{1 - P_e}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Cohen's kappa measures how much better two annotators (or an LLM vs. humans) agree beyond
    pure chance. P_o is the fraction of labels where they actually agree. P_e is the fraction
    they'd agree by chance if both randomly assigned labels according to the marginal distributions.
    The numerator P_o - P_e is the "extra" agreement beyond chance. Dividing by 1-P_e normalizes
    it: kappa=1 means perfect agreement, kappa=0 means no better than chance, kappa<0 means
    worse than chance. The rule of thumb: κ > 0.8 is excellent, 0.6–0.8 is good, below 0.6
    is questionable for high-stakes labeling.

where $P_o$ is observed agreement and $P_e$ is expected agreement by chance. Cohen's $\kappa > 0.8$ indicates excellent agreement.

**Calibration curves:** Plot LLM confidence vs. actual accuracy. A well-calibrated annotator's confidence should match its accuracy.

```python
def calibration_analysis(llm_labels, human_labels, confidences, n_bins=10):
    """Analyze LLM annotator calibration."""
    bins = np.linspace(0, 1, n_bins + 1)
    results = []

    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if mask.sum() == 0:
            continue

        bin_accuracy = (llm_labels[mask] == human_labels[mask]).mean()
        bin_confidence = confidences[mask].mean()

        results.append({
            "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}",
            "count": mask.sum(),
            "accuracy": bin_accuracy,
            "confidence": bin_confidence,
            "calibration_gap": abs(bin_accuracy - bin_confidence),
        })

    return results
```

## Code Implementation

### Complete LLM Labeling System

```python
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class LabeledExample:
    text: str
    label: str
    confidence: float
    source: str  # "llm", "human", "review"
    llm_rationale: Optional[str] = None


class LLMAnnotator:
    def __init__(self, llm_client, labels: list[str]):
        self.llm = llm_client
        self.labels = labels

    def label(self, text: str, few_shot: list[dict] = None) -> tuple[str, float]:
        prompt = self._build_prompt(text, few_shot)
        response = self.llm.generate(prompt)
        label, confidence = self._parse_response(response)
        return label, confidence

    def _build_prompt(self, text: str, few_shot: list[dict] = None) -> str:
        prompt = "Classify the following text into one of these categories: "
        prompt += ", ".join(self.labels) + ".\n\n"

        if few_shot:
            for ex in few_shot[:3]:
                prompt += f"Text: {ex['text']}\nLabel: {ex['label']}\n\n"

        prompt += f"Text: {text}\nLabel:"
        return prompt

    def _parse_response(self, response: str) -> tuple[str, float]:
        response = response.strip().lower()
        for label in self.labels:
            if label.lower() in response:
                # Simple confidence heuristic based on response length
                confidence = 0.9 if len(response) < 20 else 0.7
                return label, confidence
        return self.labels[0], 0.3  # Default with low confidence

    def label_batch(
        self, texts: list[str], few_shot: list[dict] = None
    ) -> list[LabeledExample]:
        results = []
        for text in texts:
            label, confidence = self.label(text, few_shot)
            results.append(LabeledExample(
                text=text,
                label=label,
                confidence=confidence,
                source="llm",
            ))
        return results
```

## Interview Angle

**What interviewers ask:**
- "When would you use LLMs for data labeling vs. human annotators?" — Use LLMs for tasks with clear criteria, high volume, and tight budgets. Use humans for subjective judgments, edge cases, and domain expertise. Most production systems use a hybrid: LLM labels everything, humans review uncertain cases.
- "How do you ensure LLM annotation quality?" — Calibrate against human-labeled gold data, measure inter-annotator agreement (Cohen's kappa), use confidence scoring to route uncertain cases to humans, and continuously monitor with spot checks.
- "What's the cost difference between LLM and human labeling?" — 100-1000x cheaper for LLMs ($0.001-0.01 vs. $1-5 per label). But quality varies by task. The hybrid approach gets 80-90% of the cost savings with quality close to human-only labeling.

**What they look for:**
- Understanding that LLMs are tools for augmentation, not wholesale replacement
- Knowledge of quality assurance techniques (calibration, agreement metrics)
- Practical awareness of when to use which approach

## Common Follow-Up Questions

1. **How do you handle label noise from LLM annotations?**

   Use noise-robust training techniques (loss correction, confident learning), majority voting across multiple LLM samples, and human review for high-impact labels. Track noise rates and adjust thresholds accordingly.
2. **Can you use multiple LLMs for labeling?**

   Yes. Ensemble labeling (multiple LLMs vote) reduces individual model bias. Use different models (GPT-4, Claude, Llama) and aggregate with majority voting or learned weighting.
3. **How do you handle class imbalance in LLM labeling?**

   LLMs may bias toward majority classes. Use balanced few-shot examples, class-specific prompts, or post-hoc calibration to correct distributional bias.
4. **What about labeling for generative tasks (not classification)?**

   LLMs can evaluate generation quality (fluency, relevance, factuality) using Likert scales or pairwise comparisons. This is how preference data for RLHF is often generated.

## Common Mistakes & Misconceptions

- **No validation against human labels**: Always measure LLM agreement with human annotators on a sample. Without this, you're flying blind on quality.
- **Using LLM labels without confidence**: Low-confidence labels are noisy. Filter or route them to human review instead of treating all LLM labels equally.
- **Ignoring prompt sensitivity**: Small prompt changes can dramatically affect labeling quality. Test multiple prompts and calibrate on gold data before scaling.
- **Assuming LLM labels are ground truth**: LLM labels are approximations, not truth. Use them as a starting point, not a final answer, especially for subjective tasks.
- **Not tracking label provenance**: Know which labels came from LLMs vs. humans. This affects downstream model evaluation and debugging.

## Connections

- **[Synthetic Data Generation](synthetic-data-generation.md)**: LLM labeling annotates existing data; synthetic data generation creates new data. Both use LLMs as data tools and share quality control challenges.
- **[Self-Improvement](self-improvement.md)**: LLM labeling feeds the self-improvement loop — the model labels data that's used to train a better version of itself.
- **[Alignment Techniques](../guardrails-safety/alignment-techniques.md)**: RLAIF uses LLMs to generate preference labels for alignment training. The quality of these labels directly affects alignment quality.
- **[LLM Evaluation Frameworks](../evaluation/llm-evaluation-frameworks.md)**: LLM-as-judge evaluation uses the same LLM labeling techniques to evaluate model outputs. Calibration and agreement metrics apply to both.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the typical cost reduction of using LLMs versus human annotators for data labeling?", "options": ["2-5x cheaper", "10-20x cheaper", "100-1000x cheaper", "LLMs and humans cost roughly the same"], "correct": 2, "explanation": "LLMs label data at 0.001 to 0.01 per example versus 1 to 5 for human annotators, representing a 100 to 1000x cost reduction. However, LLM quality varies by task, which is why hybrid approaches are used in production."}, {"question": "In a hybrid labeling pipeline, what determines whether a label is auto-accepted, sent for human review, or sent to a human labeler?", "options": ["The length of the input text", "The LLM confidence score compared against configurable thresholds", "The number of times the LLM has seen similar examples", "A random sampling probability"], "correct": 1, "explanation": "Hybrid pipelines use confidence thresholds to route labels: high confidence labels are auto-accepted, medium confidence labels are queued for human review, and low confidence labels are sent directly to human labelers. This focuses expensive human effort on the most uncertain cases."}, {"question": "What does Cohen kappa measure in the context of LLM annotation quality?", "options": ["The speed of the LLM annotator compared to human annotators", "Inter-annotator agreement between LLM and human labels, adjusted for chance agreement", "The total cost savings from using LLMs instead of humans", "The number of labels the LLM can produce per second"], "correct": 1, "explanation": "Cohen kappa measures observed agreement between LLM and human annotators minus expected agreement by chance, normalized by 1 minus expected agreement. A kappa above 0.8 indicates excellent agreement, meaning the LLM annotator is nearly as reliable as a human."}, {"question": "What types of labeling tasks are LLMs poor at compared to humans?", "options": ["Binary classification and named entity recognition", "Subjective judgments like sarcasm detection, cultural nuance, and complex domain expertise", "Translation quality assessment and sentiment analysis", "Fact-checking against known sources"], "correct": 1, "explanation": "LLMs struggle with tasks requiring subjective judgment, cultural nuance, sarcasm detection, and deep domain expertise. They excel at tasks with clear criteria like sentiment analysis, entity extraction, and topic classification where the labeling rules are well-defined."}, {"question": "What is the role of active learning in an LLM labeling pipeline?", "options": ["It trains the LLM on all available unlabeled data simultaneously", "It selects the most uncertain or diverse examples for human labeling to maximize the value of limited human annotation budget", "It automatically generates new labels without any human involvement", "It replaces the LLM with a smaller model for faster labeling"], "correct": 1, "explanation": "Active learning focuses human annotation effort where it matters most by selecting examples where the LLM is most uncertain or that are most diverse in the data distribution. This maximizes the information gained per human label, improving the overall system quality with minimal human cost."}]'></div>

<div class="flashcard-deck" data-deck-id="llm-data-labeling" data-cards='[
  {"front": "What is the typical cost reduction of using LLMs versus human annotators?", "back": "100 to 1000 times cheaper: $0.001 to $0.01 per example for LLMs versus $1 to $5 for human annotators. However, LLM quality varies by task type."},
  {"front": "In a hybrid labeling pipeline, what determines how labels are routed?", "back": "The LLM confidence score compared against configurable thresholds. High confidence is auto-accepted, medium goes to human review, and low goes to human labeling."},
  {"front": "What does Cohen kappa measure in annotation quality?", "back": "Inter-annotator agreement between LLM and human labels, adjusted for chance agreement. A kappa above 0.8 indicates the LLM annotator is nearly as reliable as a human."},
  {"front": "What types of labeling tasks are LLMs poor at?", "back": "Subjective judgments like sarcasm detection, cultural nuance, humor quality, complex medical or legal reasoning, and ethical judgment calls where clear criteria are hard to define."},
  {"front": "What is the role of active learning in LLM labeling?", "back": "It selects the most uncertain or diverse examples for human labeling, maximizing the value of the limited human annotation budget by focusing effort on the hardest cases."},
  {"front": "How do you calibrate an LLM annotator?", "back": "Measure inter-annotator agreement against human labels, build calibration curves comparing confidence to actual accuracy, and use few-shot examples to guide the LLM labeling behavior."},
  {"front": "What is the biggest misconception about LLM labeling?", "back": "Assuming LLM labels are ground truth. They are approximations, not truth. Always validate against human labels on a sample and track label provenance for downstream debugging."}
]'></div>
