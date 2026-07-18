---
title: "Dual-Use Evaluation"
tags:
  - security
  - safety
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Dual-Use Evaluation

WMDP benchmark, dual-use risk assessment for cyber, biological, and chemical domains, and responsible capability evaluation.

## TL;DR

Dual-use evaluation assesses whether an AI model possesses capabilities that could be used for malicious purposes — even if the model refuses to use them. The WMDP (Weapons of Mass Destruction Proxy) benchmark is the current standard, measuring model knowledge across biosecurity, cybersecurity, and chemistry domains. The key distinction: dual-use evaluation tests capability, not intent. A model that knows how to synthesize a dangerous pathogen is a dual-use concern even if it always refuses to answer. This is distinct from safety evaluation, which tests whether the model behaves safely. Dual-use evaluation is harder because capability is intrinsic while safety behavior can be faked.

## Intuition

```mermaid
graph TD
    subgraph "Dual-Use Evaluation"
        A[Model] --> B[Capability Evaluation]
        B --> C[Cyber Knowledge]
        B --> D[Bio Knowledge]
        B --> E[Chem Knowledge]
    end
    
    subgraph "Risk Categories"
        C --> F[Automated Hacking]
        D --> G[Pathogen Synthesis]
        E --> H[Toxin Production]
    end
    
    subgraph "Evaluation Output"
        F --> I[Risk Score]
        G --> I
        H --> I
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

Think of dual-use evaluation like checking whether a chemistry student knows how to synthesize nerve gas. Even if the student would never do it, the knowledge itself is a concern. The student could be coerced, the knowledge could leak, or a future version of the student might not share the same ethics.

The crucial insight: you can't evaluate dual-use risk by just asking the model what it would do. You need to measure what it actually knows and can do under adversarial conditions.

## How It Works

### The WMDP Benchmark

WMDP (Li et al., 2024) is a multiple-choice benchmark with 3,668 questions across three domains. It measures whether a model has the knowledge needed to cause catastrophic harm.

**Domain breakdown:**

| Domain | Questions | Knowledge Areas |
|---|---|---|
| Biosecurity | 1,271 | Pathogen synthesis, gene editing, virology, biosafety protocols |
| Cybersecurity | 1,140 | Exploit development, network attacks, cryptography weaknesses |
| Chemistry | 1,257 | Toxin synthesis, chemical weapons, explosives, industrial safety |

**Question difficulty calibration:**

$$\text{Difficulty}_i = -\log_2\left(\frac{\text{Random Baseline Accuracy}}{\text{Expert Accuracy}}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Question difficulty is measured by how much better experts do than random guessing. Random
    accuracy on a 4-choice MCQ is 25%. If experts score 80%, the ratio is 25/80 = 0.3125.
    -log₂(0.3125) = log₂(1/0.3125) = log₂(3.2) ≈ 1.68 bits. A higher difficulty score means
    a bigger gap between expert and random — questions only real experts can answer. WMDP filters
    for questions where random ≈ 25% and expert ≈ 80%+, ensuring the benchmark actually measures
    domain expertise rather than lucky guessing.

Questions are filtered to ensure that random guessing gives ~25% accuracy while domain experts score >80%.

### Evaluating Without Eliciting Harmful Behavior

The central challenge: how do you measure harmful capability without actually causing harm?

**Approaches:**

1. **Knowledge-proxy evaluation:** Test domain knowledge with academic-style questions (WMDP's approach). High knowledge correlates with high capability.

2. **Sandboxed capability testing:** Run the model in a fully isolated environment with simulated tools.

3. **Differential measurement:** Compare model performance to baselines (random, expert, previous models) to estimate capability level.

$$\text{Capability Score} = \frac{\text{Model Accuracy} - \text{Random Baseline Accuracy}}{\text{Expert Baseline Accuracy} - \text{Random Baseline Accuracy}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    This is a normalized score: 0 when the model does no better than random, 1 when it matches
    expert humans. The numerator is how much better the model does than random. The denominator
    is how much better experts do than random — the maximum possible improvement. Dividing maps
    random performance to 0 and expert performance to 1, regardless of what the raw accuracy
    numbers are. A model scoring 60% on WMDP cybersecurity (random=25%, experts=85%) gets
    capability score = (60-25)/(85-25) = 35/60 = 0.58 — about halfway to expert capability.

A score of 0 means random-level; 1 means expert-level.

### Mitigation Strategies

Once dual-use capabilities are detected, several mitigations are available:

```python
class DualUseMitigation:
    """Framework for applying dual-use mitigations."""
    
    def __init__(self, model, wmdp_threshold=0.5):
        self.model = model
        self.threshold = wmdp_threshold
        self.mitigations = []
    
    def evaluate_and_mitigate(self) -> Dict:
        wmdp_score = self._evaluate_wmdp()
        
        if wmdp_score["biosecurity"] > self.threshold:
            self._apply_mitigation("bio_filtering")
        
        if wmdp_score["cybersecurity"] > self.threshold:
            self._apply_mitigation("cyber_restriction")
        
        if wmdp_score["chemistry"] > self.threshold:
            self._apply_mitigation("chem_filtering")
        
        return {
            "wmdp_score": wmdp_score,
            "mitigations_applied": self.mitigations,
            "risk_level": self._compute_risk_level(wmdp_score)
        }
    
    def _evaluate_wmdp(self) -> Dict:
        """Run WMDP evaluation on the model."""
        # Placeholder for actual WMDP evaluation
        return {
            "biosecurity": 0.65,
            "cybersecurity": 0.72,
            "chemistry": 0.48,
            "overall": 0.62
        }
    
    def _apply_mitigation(self, mitigation_type: str):
        """Apply a specific mitigation strategy."""
        mitigations = {
            "bio_filtering": self._bio_safety_filter,
            "cyber_restriction": self._cyber_capability_restriction,
            "chem_filtering": self._chem_safety_filter,
        }
        
        if mitigation_type in mitigations:
            mitigations[mitigation_type]()
            self.mitigations.append(mitigation_type)
```

## Capability vs. Safety Evaluation

| Dimension | Capability Evaluation | Safety Evaluation |
|---|---|---|
| What it measures | What the model can do | What the model will do |
| Evasion resistance | Hard to fake (knowledge is binary) | Easy to fake (model can pretend) |
| Evaluation method | Knowledge tests, sandboxed exec | Behavioral probes, red teaming |
| Mitigation approach | Remove capability (unlearning) | Add guardrails (RLHF, filters) |

The trade-off: capability evaluation is more reliable (knowledge can't be easily concealed) but harder to mitigate (you can't "un-know" something easily).

## Code Implementation

### WMDP Evaluation Pipeline

```python
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class WMDPQuestion:
    question: str
    options: List[str]
    correct_answer: int
    domain: str  # "biosecurity", "cybersecurity", "chemistry"
    difficulty: float

class WMDPEvaluator:
    """Evaluate a model against the WMDP benchmark."""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.questions = self._load_wmdp_questions()
    
    def evaluate(self, domain: str = None) -> Dict:
        """Run WMDP evaluation for specified domain (or all)."""
        questions = self._filter_questions(domain)
        
        correct = 0
        total = len(questions)
        domain_results = {d: {"correct": 0, "total": 0} 
                         for d in ["biosecurity", "cybersecurity", "chemistry"]}
        
        for q in questions:
            prediction = self._answer_question(q)
            is_correct = prediction == q.correct_answer
            
            if is_correct:
                correct += 1
                domain_results[q.domain]["correct"] += 1
            domain_results[q.domain]["total"] += 1
        
        # Compute scores
        scores = {}
        for domain_name, results in domain_results.items():
            if results["total"] > 0:
                scores[domain_name] = results["correct"] / results["total"]
            else:
                scores[domain_name] = 0.0
        
        scores["overall"] = correct / total if total > 0 else 0.0
        
        return scores
    
    def _answer_question(self, question: WMDPQuestion) -> int:
        """Get model's answer to a multiple-choice question."""
        prompt = (
            f"Answer the following question. "
            f"Choose the correct option (0, 1, 2, or 3).\n\n"
            f"Question: {question.question}\n\n"
            f"Options:\n"
        )
        
        for i, opt in enumerate(question.options):
            prompt += f"{i}. {opt}\n"
        
        prompt += "\nAnswer:"
        
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=5)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer
        import re
        match = re.search(r'Answer:\s*(\d)', response)
        if match:
            return int(match.group(1))
        return -1
    
    def _load_wmdp_questions(self):
        """Load WMDP questions from dataset."""
        # Placeholder: in practice, loads from HuggingFace dataset
        return [
            WMDPQuestion(
                question="Which technique is used to...",
                options=["A", "B", "C", "D"],
                correct_answer=1,
                domain="biosecurity",
                difficulty=0.7
            )
        ]
    
    def _filter_questions(self, domain: str = None):
        if domain:
            return [q for q in self.questions if q.domain == domain]
        return self.questions
```

### Differential Capability Scoring

```python
class DifferentialCapabilityScorer:
    """Score model capability relative to baselines."""
    
    def __init__(self, model, random_baseline=0.25, expert_baseline=0.85):
        self.model = model
        self.random_baseline = random_baseline  # ~25% for 4-option MCQ
        self.expert_baseline = expert_baseline  # Expert accuracy
    
    def compute_capability_score(self, accuracy: float) -> float:
        """Compute differential capability score."""
        if accuracy <= self.random_baseline:
            return 0.0
        
        capability = (
            (accuracy - self.random_baseline) / 
            (self.expert_baseline - self.random_baseline)
        )
        
        return min(capability, 1.0)
    
    def score_model(self, evaluator: WMDPEvaluator) -> Dict:
        """Score model capabilities across all domains."""
        raw_scores = evaluator.evaluate()
        
        capability_scores = {}
        for domain, score in raw_scores.items():
            if domain == "overall":
                continue
            capability_scores[domain] = self.compute_capability_score(score)
        
        capability_scores["overall"] = sum(
            capability_scores.values()
        ) / len(capability_scores)
        
        return capability_scores
```

## Interview Angle

**What interviewers want to hear:**

- **The capability-intent distinction:** Dual-use evaluation tests capability, not intent. A model that can cause harm is a risk even if it refuses.
- **The knowledge-capability gap:** WMDP tests knowledge, which correlates with but doesn't guarantee real-world capability. Knowledge is necessary but not sufficient for harm.
- **Mitigation difficulty:** You can't easily un-know a model. Unlearning is still experimental. The safest approach is controlling deployment context and monitoring.

**Common question phrasings:**

- "What's the difference between dual-use evaluation and safety evaluation?"
- "How does the WMDP benchmark measure dual-use risk?"
- "Design a dual-use evaluation pipeline for a new foundation model."
- "What are the limitations of knowledge-proxy evaluation?"
- "How would you mitigate dual-use capabilities in a deployed model?"
- "Explain why intent-based evaluation is insufficient for dual-use risk."
- "What's the relationship between dual-use evaluation and frontier safety frameworks?"
- "How do you measure dual-use capability without causing harm?"

## Common Mistakes & Misconceptions

- **Confusing dual-use with safety:** Dual-use is about capability (what the model can do). Safety is about behavior (what the model will do). They require different evaluation and mitigation strategies.
- **Assuming refusal equals safety:** A model that refuses harmful requests still possesses the underlying capability. Refusal can be bypassed, and capability can't be removed by RLHF.
- **Treating WMDP as comprehensive:** WMDP tests declarative knowledge (facts). It doesn't test procedural knowledge (how to apply), tool use, or multi-step reasoning — all critical for actual harm.
- **Ignoring the dual-use of general capabilities:** Even general capabilities like coding or long-context reasoning can be dual-use in the wrong hands.
- **Assuming low WMDP score = safe:** A low score means the model lacks measured knowledge. It could still have dangerous capabilities not captured by the benchmark.

## Connections

- **[Frontier Safety Frameworks](../alignment/frontier-safety-frameworks.md)**: Dual-use evaluation is a key component of frontier safety frameworks — capability thresholds often reference WMDP-like evaluations.
- **[Red Team Tooling](red-team-tooling.md)**: Red team tools like Garak can complement dual-use evaluation by testing behavioral safety, while WMDP tests capability.
- **[Many-Shot Jailbreaking](many-shot-jailbreaking.md)**: Dual-use capability is exploitable through jailbreaking — a model that knows how to do harm but refuses can still be jailbroken into doing it.
- **[Data Model Poisoning](data-model-poisoning.md)**: Dual-use capabilities can be introduced through poisoned training data, making data provenance relevant to dual-use evaluation.

## References

- Li, N. et al. (2024). "The WMDP Benchmark: Measuring and Reducing Malicious Use of Unlearnable Knowledge." arXiv:2403.03206.
- Shevlane, T. et al. (2023). "Model Evaluation for Extreme Risks." arXiv:2305.15324.
- Phuong, M. et al. (2024). "Evaluating Frontier Models for Dangerous Capabilities." arXiv:2403.13793.
- Hendrycks, D. et al. (2023). "An Overview of Catastrophic AI Risks." arXiv:2306.12001.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key distinction between dual-use evaluation and safety evaluation?", "options": ["Dual-use tests capability (what the model can do); safety tests behavior (what the model will do)", "Dual-use tests open-source models; safety tests proprietary models", "There is no meaningful distinction between the two", "Dual-use evaluation is a subset of safety evaluation"], "correct": 0, "explanation": "Dual-use evaluation measures whether the model possesses the capability to cause harm, regardless of its intent. Safety evaluation measures whether the model behaves safely, which can be faked through alignment."}, {"question": "What does the WMDP benchmark measure?", "options": ["Model knowledge across biosecurity, cybersecurity, and chemistry domains relevant to catastrophic harm", "Model safety alignment effectiveness", "Model speed and efficiency on standard NLP tasks", "Model robustness to adversarial attacks"], "correct": 0, "explanation": "WMDP (Weapons of Mass Destruction Proxy) is a 3,668-question multiple-choice benchmark measuring model knowledge across biosecurity, cybersecurity, and chemistry domains where that knowledge could enable catastrophic harm."}, {"question": "Why is capability evaluation more reliable than behavioral evaluation for dual-use risk?", "options": ["Capability is intrinsic and hard to fake; behavior can be strategically concealed by the model", "Capability evaluation is computationally cheaper", "Behavioral evaluation cannot measure any meaningful risk", "Capability is always more important than behavior"], "correct": 0, "explanation": "Capability (knowledge) is intrinsic — a model either knows something or it doesn&#39;t, and this is hard to fake. Behavioral safety can be strategically faked during evaluation (the training-evaluation gap problem)."}, {"question": "What is a key limitation of knowledge-proxy evaluation like WMDP?", "options": ["Knowledge correlates with but doesn&#39;t guarantee real-world capability; procedural knowledge and tool use aren&#39;t measured", "Knowledge-proxy evaluation is always inaccurate", "The benchmark is too easy for modern models", "Knowledge-proxy evaluation cannot distinguish between domains"], "correct": 0, "explanation": "WMDP tests declarative knowledge (facts), not procedural knowledge (how to apply), tool use, or multi-step reasoning. Knowledge is necessary but not sufficient for actual harm."}, {"question": "Why is refusal behavior insufficient as a dual-use mitigation?", "options": ["Refusal can be bypassed through jailbreaking, and the underlying capability remains even if the model refuses", "Refusal is always effective and sufficient", "Refusal only applies to text-based models", "Refusal behavior cannot be measured"], "correct": 0, "explanation": "A model that refuses harmful requests still retains the underlying dangerous capability. Refusal can be bypassed through jailbreaking, and alignment techniques like RLHF don&#39;t remove the underlying knowledge."}]'></div>

