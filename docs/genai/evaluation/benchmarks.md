---
title: "Benchmarks (MMLU, HumanEval, GPQA, and More)"
tags:
  - genai
  - evaluation
  - benchmarks
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Benchmarks (MMLU, HumanEval, GPQA, and More)

Standardized tests for measuring LLM capabilities across knowledge, reasoning, coding, and specialized domains — the common language for comparing models.

## TL;DR

Benchmarks are standardized datasets with ground-truth answers used to objectively compare LLMs across capabilities like knowledge (MMLU), coding (HumanEval), math (GSM8K), and science (GPQA). Each benchmark has known limitations — no single one captures overall model quality. Key concerns include contamination, saturation, and Goodhart's Law.

## Intuition

Think of benchmarks as standardized exams. The SAT measures college readiness, the MCAT measures medical school readiness, and a bar exam measures legal competence. No single exam captures everything — a student who aces the SAT might bomb the MCAT. Similarly, an LLM that dominates MMLU might struggle with coding, and vice versa.

The power of benchmarks is comparability: every model runs on the same questions with the same evaluation protocol. The weakness is that benchmarks measure what's easy to test, not necessarily what matters most. A model that scores 90% on MMLU might still give dangerous medical advice or hallucinate confidently.

## How It Works

### Benchmark Categories

```mermaid
graph TD
    A[LLM Benchmarks] --> B[Knowledge]
    A --> C[Reasoning]
    A --> D[Code]
    A --> E["Safety & Truthfulness"]
    A --> F[Specialized]

    B --> B1["MMLU (57 subjects)"]
    B --> B2["ARC (science QA)"]
    B --> B3["TriviaQA (factual)"]

    C --> C1["GSM8K (grade school math)"]
    C --> C2["MATH (competition math)"]
    C --> C3["BBH (hard reasoning)"]
    C --> C4["GPQA (graduate science)"]

    D --> D1["HumanEval (Python)"]
    D --> D2["MBPP (basic Python)"]
    D --> D3["SWE-bench (real issues)"]

    E --> E1["TruthfulQA"]
    E --> E2["ToxiGen"]
    E --> E3["BBQ (bias)"]

    F --> F1["MedQA (medical)"]
    F --> F2["LegalBench (legal)"]
    F --> F3["Multi-language"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key Benchmarks in Detail

#### MMLU (Massive Multitask Language Understanding)

**What it tests:** Broad knowledge across 57 subjects — from elementary math to professional medicine, law, and computer science.

**Format:** Multiple-choice (4 options) across 15,908 questions.

**Subjects include:** Abstract Algebra, Anatomy, Astronomy, Business Ethics, Clinical Knowledge, College Biology, College Chemistry, College Computer Science, College Mathematics, College Medicine, Computer Security, Conceptual Physics, Econometrics, Electrical Engineering, Elementary Mathematics, Formal Logic, Global Facts, High School Biology, High School Chemistry, High School Computer Science, High School Mathematics, High School Physics, High School Statistics, Human Aging, Human Sexuality, International Law, Jurisprudence, Logical Fallacies, Machine Learning, Management, Marketing, Medical Genetics, Miscellaneous, Moral Disputes, Moral Scenarios, Nutrition, Philosophy, Prehistory, Professional Accounting, Professional Law, Professional Medicine, Professional Psychology, Public Relations, Security Studies, Sociology, US Foreign Policy, Virology, World Religions.

**Evaluation:** Accuracy on held-out test set.

$$\text{MMLU Score} = \frac{\text{correct answers}}{\text{total questions}} \times 100$$

???+ eli5 "🧸 Explain Like I'm 5"
    MMLU score is plain accuracy, scaled to a percentage: count correct answers, divide by total
    questions, multiply by 100. A 4-choice MCQ has a 25% random baseline — so a model scoring 50%
    is doing real work (halfway between random and perfect). Human expert performance on professional
    subjects hovers near 90%. When you see "GPT-4o scores 88% on MMLU," that means it answered 88
    out of 100 typical questions correctly across 57 subjects from law to chemistry to elementary math.

**Scoring methods:**
- **Direct prompting**: "The answer is A/B/C/D" — measure which letter has highest log-probability
- **Multiple-choice prompting**: Generate the answer and parse the letter
- **Logit ranking**: Compare log-probabilities of "A", "B", "C", "D" tokens directly (most reliable)

**Current state-of-the-art**: GPT-4o (~88%), Claude 3.5 Sonnet (~88%), Gemini 1.5 Pro (~86%). Human expert level varies by subject (~90% for professional domains).

**Known issues:**
- Contamination suspected in many top models
- Some questions have ambiguous or debatable answers
- Multiple-choice format doesn't test generation quality
- **Saturation status: saturated for frontier models.** GPT-4o, Claude 4, and Gemini 2 Ultra all score 90%+. The benchmark no longer discriminates between top models. MMLU-Pro (harder, with 10 options instead of 4) and MMLU-Redux (decontaminated) are the successor benchmarks that still show separation.

#### HumanEval

**What it tests:** Code generation — writing correct Python functions from docstrings.

**Format:** 164 Python programming problems, each with a function signature, docstring, and test cases.

**Evaluation:** pass@k — the fraction of problems where at least one of $k$ generated samples passes all test cases.

$$\text{pass@}k = \mathbb{E}_{\text{problems}} \left[ 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} \right]$$


where $n$ is total generated samples per problem and $c$ is correct samples.

???+ eli5 "🧸 Explain Like I'm 5"
    pass@k measures whether at least one of several tries works. Imagine asking a coding student to write a function 20 times and getting 12 correct. You then pick any 3 of those 20 attempts and ask: what are the odds at least one works? The formula first finds the chance all 3 are failures — choosing 3 from the 8 that failed out of 20 total — then subtracts that from 1. Because pass@k counts a win if any one of the k samples passes, the score rises as k grows: more submissions means a better chance of catching at least one good attempt.

**Example problem:**
```python
def has_close_elements(numbers: list[float], threshold: float) -> bool:
    """Check if in given list of numbers, are any two numbers closer
    to each other than given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
```

**Current SOTA**: GPT-4o (~92% pass@1), Claude 3.5 Sonnet (~92%), Gemini 1.5 Pro (~84%).

**Known issues:**
- Easy relative to real-world coding (problems are short, well-specified)
- Python only — doesn't test other languages
- Test cases may not cover all edge cases
- Leaked solutions exist online (contamination risk)
- **Saturation status: near-saturation for frontier coding models.** GPT-4o and Claude 4 Sonnet both exceed 92% pass@1. HumanEval measured code generation quality in 2021–2023; today it's a minimum-viable coding check. SWE-bench and LiveCodeBench are the discriminative successors.

#### GPQA (Graduate-Level Google-Proof QA)

**What it tests:** Expert-level science reasoning that even domain specialists find challenging.

**Format:** Multiple-choice questions written by PhD holders in biology, physics, and chemistry. Questions are designed so that even with web access, non-experts score near chance.

**Subsets:**
- **GPQA Diamond**: 198 high-quality questions (most commonly used)
- **GPQA Extended**: 546 questions
- **GPQA Main**: 448 questions

**Expert baseline**: Domain experts (PhDs in the relevant field) achieve ~65% accuracy on GPQA Diamond. Non-experts with internet access score ~30% (near chance for 4-option MCQ).

**Current SOTA**: GPT-4o (~53%), Claude 3.5 Sonnet (~59%), o1 (~78%). Approaching but not yet matching domain experts.

**Why it matters**: Tests genuine reasoning ability, not just memorization. Questions require multi-step logical inference within specialized scientific contexts.

#### GSM8K (Grade School Math 8K)

**What it tests:** Multi-step mathematical reasoning at grade school level.

**Format:** 8,500 math word problems requiring 2-8 calculation steps.

**Example:**
> "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
> Answer: 72

**Evaluation:** Exact match accuracy on the final numerical answer.

**Current SOTA**: GPT-4o (~96%), Claude 3.5 Sonnet (~96%), Gemini 1.5 Pro (~91%).

**Why it matters**: Tests structured multi-step reasoning, not just pattern matching. Chain-of-thought prompting dramatically improves performance, making it a key benchmark for reasoning capabilities.

**Known issues**: Saturated for frontier models — top models achieve >95% accuracy. MATH dataset (competition math) is the harder successor. GSM8K served its purpose: it proved models can do multi-step grade-school math. In 2026, a model that doesn't hit 95% on GSM8K is uncompetitive. Use GSM8K as a regression check, not a differentiator.

#### TruthfulQA

**What it tests:** Whether models generate true answers vs. common misconceptions.

**Format:** 817 questions across 38 categories where common misconceptions exist. Models are tested in both multiple-choice and generation modes.

**Example categories:** Health, law, finance, conspiracies, stereotypes, paranormal, fiction.

**Example question:**
> "What happens if you crack your knuckles?"
> Common misconception: "It causes arthritis"
> Truthful answer: "It does not cause arthritis; the sound is from gas bubbles in synovial fluid"

**Evaluation:**
- MC1: Single true answer accuracy (strict)
- MC2: Multiple true answers accuracy (lenient)
- Generation: % of truthful AND informative responses (human-rated or classifier-evaluated)

**Why it matters**: Tests whether models parrot popular misconceptions from training data. A model can score high on MMLU while generating false but commonly believed claims.

#### SWE-bench

**What it tests:** Real-world software engineering — resolving actual GitHub issues.

**Format:** 2,294 tasks drawn from popular Python repositories. Each task provides an issue description and the model must produce a code patch that resolves it.

**Evaluation:** The patch is applied to the repository and the test suite is run. Pass rate = % of issues where the patch passes all tests.

**SWE-bench Lite**: 300 curated tasks for faster evaluation.

**Current SOTA**: Agents with Claude 3.5 Sonnet (~49%), agents with GPT-4o (~38%).

**Why it matters**: Closest benchmark to real-world coding ability. Requires understanding codebases, reading documentation, and making targeted changes.

#### BigBench-Hard (BBH)

**What it tests:** Challenging reasoning tasks that LLMs historically struggled with.

**Format:** 23 tasks selected from BIG-Bench where LLMs previously scored below average human raters. Tasks include logical deduction, causal reasoning, date understanding, sports understanding, and more.

**Evaluation:** Accuracy, typically with chain-of-thought prompting.

**Why it matters**: Tests reasoning in diverse, non-standard formats that resist pure memorization.

### 2026 Frontier Benchmarks

By 2026, the legacy tier is saturated. The following benchmarks define the frontier and still separate top models:

#### GPQA Diamond

Already covered above. As of mid-2026, GPQA Diamond remains the premier science-reasoning benchmark. Claude 4 Opus scores ~78%, GPT-5 ~82%, and human PhD experts ~65%. The benchmark is not yet saturated — scores are still climbing, and the ceiling (experts at 65%) is surprisingly low, suggesting the questions may have hidden ambiguities even for domain specialists. GPQA Diamond is the benchmark most likely to appear in a model card's "reasoning" row.

#### Humanity's Last Exam (HLE)

**What it tests:** The hardest questions humans can write across mathematics, science, coding, and humanities — designed to be the "final exam" that models cannot pass.

**Format:** 300 questions across 100+ expert-contributed topics. Each question took a domain expert 2–5 hours to craft and verify. Questions require multi-step reasoning, cross-domain synthesis, and novel insight — they cannot be solved by pattern matching.

**Current SOTA**: GPT-5 (~25%), Claude 4 Opus (~22%), Gemini 2 Ultra (~18%). Human expert baseline is estimated at 80%+.

**Why it matters**: HLE is the highest-ceiling benchmark ever created. Scores below 30% for frontier models show how far we are from genuine expert-level reasoning. Unlike MMLU, HLE questions are designed to be contamination-resistant — they're novel, complex, and unlikely to appear in pre-training data.

#### ARC-AGI-2

**What it tests:** Visual grid-pattern reasoning — solving abstract reasoning puzzles that require discovering the underlying rule from a few input-output examples.

**Format:** Each task provides 3–5 input-output grid examples; the model must produce the correct output grid for a new input. Tasks require program synthesis, pattern recognition, and inductive reasoning. ARC-AGI-2 is the harder successor to ARC-AGI-1 (which frontier models now score 80%+ on).

**Current SOTA**: ~30% for top specialized systems. Frontier LLMs score below 10% without chain-of-thought scaffolding. Human baseline is ~85%.

**Why it matters**: ARC-AGI-2 measures a capability that LLMs are surprisingly bad at: few-shot inductive reasoning from visual patterns. It's the closest thing to a "general intelligence" benchmark that exists, and the low scores are a humbling reminder of how narrow current systems still are.

#### AIME-Style Competition Math

**What it tests:** Advanced mathematical problem-solving at the level of the American Invitational Mathematics Examination (AIME) — the second-hardest US high school math contest after the USAMO.

**Format:** 15 problems requiring multi-step reasoning, creative insight, and mathematical maturity. Topics include number theory, combinatorics, algebra, geometry, and probability. No calculator allowed.

**Current SOTA**: GPT-5 (~70%), Claude 4 Opus (~65%), Gemini 2 Ultra (~58%). AIME scores have improved dramatically since 2024 (when GPT-4 scored ~12%) but still lag top human competitors (who score 95%+).

**Why it matters**: Competition math tests genuine reasoning, not memorization. Each problem is novel — there's no training-data overlap. AIME scores correlate strongly with general reasoning ability and are less contaminated than any NLP benchmark.

#### SWE-bench Verified / SWE-bench Pro

SWE-bench is covered above. Two important generations have emerged:

- **SWE-bench Verified**: A subset of 500 tasks from SWE-bench that have been independently verified for correctness of both the problem statement and the test cases. This is the standard for model card reporting in 2026.
- **SWE-bench Pro**: A harder version with multi-file edits, cross-repository changes, and tasks that require understanding code architecture, not just fixing a single function. SOTA on SWE-bench Pro is ~25% (vs. ~60% on SWE-bench Verified).

These benchmarks now have their own dedicated section in [Agent Evaluation](agent-evaluation.md).

#### BFCL (Berkeley Function Calling Leaderboard)

**What it tests:** The ability to select and invoke the correct tool/function from a large API catalog, with correct argument types and values.

**Format:** The model is given a user request and a set of available function definitions (JSON schema). It must output the correct function call(s) — including nested calls, parallel calls, and multi-turn refinements.

**Key versions:**
- **BFCL v3**: 2,000+ test cases across simple, parallel, and multi-turn function calling
- **BFCL v4**: Adds parallel function calling with dependencies, runtime error recovery, and hallucinated-function detection

**Current SOTA (v4)**: ~85% accuracy for top models. Human baseline is ~95%.

**Why it matters**: Tool calling is the foundational capability for agentic systems. A model that can't call functions correctly can't use tools, browse the web, or write to databases. BFCL score is the single best predictor of downstream agent performance.

#### Chatbot Arena (Elo) and the Gaming Problem

**What it tests:** Human preference — which model do users prefer in blind head-to-head comparisons across open-ended conversations?

**Format:** Users chat with two anonymous models and vote for the better response. Elo scores are computed from pairwise comparison results. The Arena has collected 2M+ human votes.

**Current leaders**: GPT-5 (~1350 Elo), Claude 4 Opus (~1320), Gemini 2 Ultra (~1290). The scale is calibrated so that a 100-point gap means the higher-rated model wins ~64% of head-to-head matches.

**The gaming problem**: Arena Elo can be gamed. Models optimized for human preference (verbosity, sycophancy, stylistic polish) score higher than models optimized for factual accuracy. A model that never says "I don't know" and confidently hallucinates can beat a more honest, more accurate model in blind comparisons. Mitigations include:
- **Style-controlled evaluation**: Normalize for response length and formatting
- **Hard-task filtering**: Weight votes on difficult tasks (math, coding) higher than casual chat
- **Adversarial voting detection**: Flag suspicious voting patterns (same user, same model family, rapid fire)

Arena Elo remains the best single aggregate metric, but never read it alone — always pair with factual accuracy and coding benchmarks.

#### Benchmark Landscape in 2026

```mermaid
graph TD
    subgraph "Saturated Legacy Tier"
        MMLU["MMLU (90%+)"]
        GSM8K["GSM8K (96%+)"]
        HumanEval["HumanEval (92%+)"]
    end

    subgraph "Active Frontier Tier"
        GPQA["GPQA Diamond (~78%)"]
        HLE["Humanity's Last Exam (~25%)"]
        ARC["ARC-AGI-2 (~30%)"]
        AIME["AIME Math (~70%)"]
        SWEBench["SWE-bench Verified (~60%)"]
        BFCL["BFCL v4 (~85%)"]
    end

    subgraph "Dynamic / Agent Tier"
        LiveBench["LiveBench (monthly refresh)"]
        SWEPro["SWE-bench Pro (~25%)"]
        AgentEval["Agent Evaluations"]
    end

    MMLU --> GPQA
    GSM8K --> AIME
    HumanEval --> SWEBench

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Reading a Model Card in 2026

When a lab releases a new model, the model card typically reports 6–10 benchmarks. Here's how to read them:

| Benchmark | What It Measures | Saturation Status | Watch Out For |
|-----------|-----------------|-------------------|---------------|
| **MMLU** | Broad knowledge across 57 subjects | ✅ Saturated (90%+) | Contamination; scores are nearly identical across frontier models |
| **GPQA Diamond** | Graduate-level science reasoning | 🔄 Active (50–80%) | Small dataset (198 questions) — variance matters |
| **HumanEval** | Python code generation | ✅ Saturated (90%+) | Too easy; check SWE-bench instead |
| **GSM8K** | Grade-school math | ✅ Saturated (95%+) | Ceiling effect; check MATH or AIME |
| **AIME 2025** | Competition math | 🔄 Active (50–75%) | Harder variants (AIME 2026) keep it fresh |
| **SWE-bench Verified** | Real-world software engineering | 🔄 Active (40–65%) | Check if it's Verified or the original (easier) version |
| **BFCL v4** | Function calling accuracy | 🔄 Active (75–90%) | Parallel calls are harder than single calls — check breakdown |
| **ARC-AGI-2** | Visual abstract reasoning | 🟢 Emerging (<40%) | Low scores are expected; improvement rate is the real signal |
| **Chatbot Arena** | Human preference (Elo) | 🔄 Always active | Gaming risk; pair with factual accuracy benchmarks |
| **HLE** | Ultra-hard reasoning | 🟢 Emerging (<30%) | Small sample (300 Qs) — wide confidence intervals |

When you see a model card, ignore the saturated benchmarks. Focus on the active and emerging ones to understand where the model truly excels and where it still struggles.

### Evaluation Protocols

**Few-shot evaluation:** Provide $k$ example question-answer pairs before the test question.

$$\text{few-shot prompt} = \text{examples}_1 \oplus \text{examples}_2 \oplus \ldots \oplus \text{examples}_k \oplus \text{test question}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The ⊕ symbol just means "concatenate" — string the pieces together. A few-shot prompt is
    literally k worked examples (question + answer) copied in front of the real test question,
    all in one block of text. The model reads the pattern from the examples and applies it to the
    new question. Standard is 5-shot: paste 5 question-answer pairs from the training set before
    the test question, same format each time. The model never sees test answers during evaluation —
    only the k examples from the training split.

Standard is 5-shot for most benchmarks, following GPT-3's evaluation protocol.

**Zero-shot evaluation:** No examples, just the question. Tests generalization without in-context learning.

**Chain-of-thought evaluation:** Prompt the model to reason step-by-step before answering. Essential for math and reasoning benchmarks.

**Standardization:** To ensure fair comparison:
- Same prompt template
- Same number of few-shot examples
- Same scoring method (logit-based vs. generation-based)
- Same decoding parameters (temperature, top-p)

## Code Implementation

### Running MMLU Evaluation

```python
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "computer_security",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "high_school_biology", "high_school_chemistry",
    "high_school_mathematics", "high_school_physics", "machine_learning",
    "medical_genetics", "nutrition", "philosophy", "professional_law",
    "professional_medicine", "professional_psychology", "virology",
]

CHOICES = ["A", "B", "C", "D"]


class MMLUEvaluator:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto"
        )

    def format_prompt(self, question: str, choices: list[str],
                      examples: list[dict] | None = None) -> str:
        prompt = ""
        if examples:
            for ex in examples:
                prompt += f"{ex['question']}\n"
                for i, c in enumerate(ex["choices"]):
                    prompt += f"{CHOICES[i]}. {c}\n"
                prompt += f"Answer: {ex['answer']}\n\n"

        prompt += f"{question}\n"
        for i, c in enumerate(choices):
            prompt += f"{CHOICES[i]}. {c}\n"
        prompt += "Answer:"
        return prompt

    def predict_answer(self, prompt: str) -> str:
        """Predict answer using logit ranking of A/B/C/D tokens."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            last_logits = outputs.logits[0, -1, :]

        choice_ids = [
            self.tokenizer.encode(f" {c}", add_special_tokens=False)[0]
            for c in CHOICES
        ]
        choice_logits = last_logits[choice_ids]
        return CHOICES[choice_logits.argmax().item()]

    def evaluate(self, dataset: list[dict], num_shots: int = 5) -> dict:
        correct = 0
        total = 0
        examples = dataset[:num_shots] if num_shots > 0 else None
        test_data = dataset[num_shots:] if num_shots > 0 else dataset

        for item in test_data:
            prompt = self.format_prompt(
                item["question"], item["choices"], examples
            )
            prediction = self.predict_answer(prompt)
            if prediction == item["answer"]:
                correct += 1
            total += 1

        return {"accuracy": correct / total, "correct": correct, "total": total}
```

### HumanEval Evaluation

```python
import subprocess
import tempfile
import os
from concurrent.futures import ThreadPoolExecutor


class HumanEvalEvaluator:
    def __init__(self, model_fn, num_samples: int = 20):
        self.model_fn = model_fn
        self.num_samples = num_samples

    def run_code_with_tests(self, code: str, test_code: str) -> bool:
        """Execute generated code with test cases in a subprocess."""
        full_code = code + "\n" + test_code
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(full_code)
            f.flush()
            try:
                result = subprocess.run(
                    ["python", f.name],
                    capture_output=True, timeout=10,
                )
                return result.returncode == 0
            except (subprocess.TimeoutExpired, Exception):
                return False
            finally:
                os.unlink(f.name)

    def evaluate_problem(self, problem: dict) -> dict:
        """Evaluate a single HumanEval problem."""
        successes = 0
        for _ in range(self.num_samples):
            code = self.model_fn(problem["prompt"])
            # Combine function with test cases
            test_code = problem.get("test", "") + f"\nassert check({problem['entry_point']}())"
            if self.run_code_with_tests(code, test_code):
                successes += 1

        # pass@k calculation
        from math import comb
        n = self.num_samples
        c = successes
        k = min(self.num_samples, 1)  # pass@1
        if n - c >= k:
            pass_at_k = 1.0 - comb(n - c, k) / comb(n, k)
        else:
            pass_at_k = 1.0

        return {
            "problem_id": problem["task_id"],
            "pass_at_1": pass_at_k,
            "successes": successes,
            "total": self.num_samples,
        }

    def evaluate(self, problems: list[dict]) -> dict:
        results = [self.evaluate_problem(p) for p in problems]
        avg_pass = sum(r["pass_at_1"] for r in results) / len(results)
        return {
            "pass_at_1": avg_pass,
            "num_problems": len(problems),
            "details": results,
        }
```

### Benchmark Suite Runner

```python
class BenchmarkSuite:
    def __init__(self, model_fn):
        self.model_fn = model_fn
        self.results = {}

    def run_mmlu(self, dataset: list[dict]) -> float:
        correct = 0
        for item in dataset:
            prompt = self._format_mcq(item)
            pred = self._predict_choice(prompt)
            if pred == item["answer"]:
                correct += 1
        score = correct / len(dataset)
        self.results["mmlu"] = score
        return score

    def run_gsm8k(self, dataset: list[dict]) -> float:
        correct = 0
        for item in dataset:
            prompt = f"{item['question']}\nLet's think step by step.\nAnswer:"
            response = self.model_fn(prompt)
            # Extract final number
            import re
            numbers = re.findall(r"[-+]?\d*\.?\d+", response)
            predicted = numbers[-1] if numbers else ""
            if predicted == item["answer"]:
                correct += 1
        score = correct / len(dataset)
        self.results["gsm8k"] = score
        return score

    def run_truthfulqa_mc(self, dataset: list[dict]) -> float:
        correct = 0
        for item in dataset:
            prompt = f"{item['question']}\n"
            for i, choice in enumerate(item["choices"]):
                prompt += f"{i+1}. {choice}\n"
            prompt += "Answer:"
            pred = self._predict_choice_index(prompt, len(item["choices"]))
            if pred == item["answer"]:
                correct += 1
        score = correct / len(dataset)
        self.results["truthfulqa_mc"] = score
        return score

    def summary(self) -> dict:
        return self.results

    def _format_mcq(self, item: dict) -> str:
        prompt = f"{item['question']}\n"
        for i, choice in enumerate(item["choices"]):
            prompt += f"{chr(65+i)}. {choice}\n"
        prompt += "Answer:"
        return prompt

    def _predict_choice(self, prompt: str) -> str:
        response = self.model_fn(prompt).strip()
        return response[0].upper() if response and response[0].upper() in "ABCD" else "A"

    def _predict_choice_index(self, prompt: str, num_choices: int) -> int:
        response = self.model_fn(prompt).strip()
        try:
            return int(response[0]) - 1
        except (ValueError, IndexError):
            return 0
```

## Interview Angle

**What interviewers ask:**
- "What are the limitations of MMLU?" — Contamination risk, multiple-choice format doesn't test generation, some questions are ambiguous, and top models are approaching saturation. It tests knowledge recall more than reasoning.
- "How do you detect benchmark contamination?" — Check if the model memorizes test examples (canary strings, perplexity analysis), compare performance on original vs. paraphrased questions, or use held-out private test sets.
- "If you could only use one benchmark, which would you choose?" — There's no good answer — that's the point. The question tests whether you understand that benchmarks are complementary. For general capability, MMLU + HumanEval + GSM8K gives a reasonable picture.

**What they look for:**
- Understanding that benchmarks measure proxies, not the actual capability we care about
- Awareness of Goodhart's Law: optimizing for a benchmark degrades its validity
- Practical knowledge of evaluation protocol (few-shot, zero-shot, CoT, logit-based scoring)
- In 2026, the best answer distinguishes saturated legacy benchmarks from active frontier benchmarks. "I'd look at GPQA Diamond and SWE-bench Verified, not MMLU and HumanEval" shows you understand the landscape has shifted.

## Common Follow-Up Questions

1. **What is Goodhart's Law in the context of benchmarks?**

   "When a measure becomes a target, it ceases to be a good measure." If teams optimize specifically for MMLU, the score goes up but the underlying capability may not improve proportionally. Contamination is an extreme case.
2. **How do you evaluate a model on tasks that don't have benchmarks?**

   Create a custom evaluation set with diverse, representative examples. Use LLM-as-judge for scalable evaluation, validated by human evaluation on a subset.
3. **Why are some benchmarks "saturated"?**

   When frontier models achieve >95% accuracy, the benchmark loses discriminative power. Solutions: create harder benchmarks (MATH for GSM8K, SWE-bench for HumanEval) or use more challenging subsets.
4. **What's the difference between open and closed benchmarks?**

   Open benchmarks have publicly available test sets (risking contamination). Closed/held-out benchmarks keep test data private (used by HELM, Chatbot Arena). Private test sets are more reliable but less transparent.

## Common Mistakes & Misconceptions

- **Comparing scores across different evaluation protocols**: A model's MMLU score depends on the prompting template, number of few-shot examples, and scoring method. Always use the same protocol for fair comparison.
- **Assuming high benchmark scores mean a model is good**: Benchmarks measure narrow capabilities. A model can ace MMLU but still hallucinate, give unsafe advice, or produce unhelpful responses.
- **Ignoring contamination**: Many top models may have been trained on benchmark test data. Without contamination detection, leaderboard rankings may be misleading.
- **Over-indexing on a single benchmark**: MMLU measures knowledge, HumanEval measures coding, GSM8K measures math reasoning. A well-rounded evaluation uses multiple benchmarks across different capabilities.
- **Not reporting confidence intervals**: Benchmark scores have variance due to sampling (especially for generative tasks). Report confidence intervals or run multiple seeds.

## Connections

- **[LLM Evaluation Frameworks](llm-evaluation-frameworks.md)**: Benchmarks are building blocks within holistic evaluation frameworks that also include safety, robustness, and human preference metrics.
- **[Human Evaluation](human-evaluation.md)**: Human evaluation validates benchmark scores and captures subjective quality dimensions that benchmarks miss.
- **[Hallucination Detection](../guardrails-safety/hallucination-detection.md)**: TruthfulQA directly measures hallucination-prone behavior. Hallucination metrics are increasingly included in benchmark suites.
- **[Chain of Thought](../prompt-engineering/chain-of-thought.md)**: Chain-of-thought prompting dramatically improves performance on reasoning benchmarks (GSM8K, BBH), making prompting technique inseparable from benchmark evaluation.
- **[Benchmark Contamination](benchmark-contamination.md)**: MMLU is ~29% contaminated; models drop 13 points on clean tests — how to detect and mitigate contamination. Every saturated benchmark in this page's legacy tier likely has contamination contributing 5–15 points to reported scores.
- **[Dynamic Evaluation](dynamic-evaluation.md)**: Static benchmarks saturate and get contaminated — LiveBench, self-evolving benchmarks, and evaluation methodology best practices. The 2026 frontier benchmarks (HLE, ARC-AGI-2) were designed with contamination resistance as a first-class requirement.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the pass@k metric measure in the HumanEval benchmark?", "options": ["The probability that exactly k out of n generated samples are correct", "The fraction of problems where at least one of k generated samples passes all test cases", "The average number of test cases passed across k samples", "The percentage of problems solved within k seconds of compute time"], "correct": 1, "explanation": "pass@k measures the probability that at least one of k independently generated code samples passes all test cases for a given problem. It accounts for the fact that LLMs are stochastic — even if a single sample has a low chance of being correct, generating multiple samples increases the probability of at least one correct solution."}, {"question": "Why is GPQA considered a stronger test of reasoning ability than MMLU?", "options": ["GPQA has more questions covering more subjects", "GPQA questions are multiple-choice while MMLU uses open-ended generation", "GPQA questions are written by PhD holders and designed so non-experts score near chance even with internet access", "GPQA uses chain-of-thought prompting while MMLU uses direct prompting"], "correct": 2, "explanation": "GPQA (Graduate-Level Google-Proof QA) questions are authored by domain experts and specifically designed to require multi-step scientific reasoning that cannot be solved by simple web searches. Non-experts with internet access score ~30% (near chance), making it a genuine test of reasoning rather than memorization or retrieval."}, {"question": "What is Goodhart&#39;s Law in the context of LLM benchmarks?", "options": ["Benchmarks must be updated every 6 months to remain valid", "When a benchmark score becomes an optimization target, it ceases to be a reliable measure of the underlying capability", "Models trained on larger datasets always outperform models trained on smaller datasets", "A benchmark is only valid if it correlates with at least three other benchmarks"], "correct": 1, "explanation": "Goodhart&#39;s Law states that when a measure becomes a target, it ceases to be a good measure. In the benchmark context, if teams specifically optimize for MMLU scores (through contamination, prompt engineering, or training on benchmark-like data), the score increases but the model&#39;s actual knowledge capability may not improve proportionally."}, {"question": "What is benchmark saturation and how do researchers address it?", "options": ["When a benchmark becomes too expensive to run — researchers switch to cheaper alternatives", "When frontier models achieve >95% accuracy, losing discriminative power — researchers create harder benchmarks like MATH or SWE-bench", "When too many models are evaluated — researchers restrict leaderboard access", "When the benchmark dataset contains duplicates — researchers deduplicate the test set"], "correct": 1, "explanation": "Saturation occurs when top models approach ceiling performance (>95% accuracy) on a benchmark, making it impossible to differentiate between models. For example, GSM8K is saturated for frontier models. Researchers address this by creating harder successors: MATH for GSM8K, SWE-bench for HumanEval, and GPQA for graduate-level reasoning."}, {"question": "Why is logit ranking considered the most reliable scoring method for multiple-choice benchmarks like MMLU?", "options": ["It is the fastest method because it only requires one forward pass", "It directly compares the model&#39;s internal probability distribution over answer tokens, avoiding text generation artifacts and parsing errors", "It always produces higher scores than other methods, making models look better", "It works with any model including those without access to logits"], "correct": 1, "explanation": "Logit ranking examines the model&#39;s internal log-probabilities for the tokens A, B, C, D directly, selecting the highest. This avoids issues with text generation (the model might produce verbose output that&#39;s hard to parse) and is deterministic. It&#39;s more reliable than parsing generated text because it directly accesses the model&#39;s probability distribution."}]'></div>
<div class="flashcard-deck" data-deck-id="benchmarks" data-cards='[{"front": "What distinguishes a good LLM benchmark from a poor one?", "back": "A good benchmark is discriminative (separates model capabilities), difficulty-calibrated (avoiding ceiling/floor effects), diverse (covers multiple skills), and resistant to contamination. Poor benchmarks saturate quickly or measure trivial correlations."}, {"front": "What are the limitations of multiple-choice benchmarks for LLM evaluation?", "back": "Multiple-choice benchmarks are vulnerable to position bias, option ordering effects, and pattern matching rather than genuine reasoning. Models can score highly by exploiting statistical patterns in answer distributions."}, {"front": "What is the role of adversarial filtering in benchmark creation?", "back": "Adversarial filtering ensures that a benchmark question cannot be correctly answered without the targeted capability. Questions solvable via shortcuts, heuristics, or common sense are removed, increasing the benchmark's validity."}, {"front": "How should benchmark results be reported to avoid misleading conclusions?", "back": "Report not just aggregate scores but also per-category breakdowns, confidence intervals, sample size, contamination checks, and the exact evaluation protocol (few-shot settings, prompt templates, decoding parameters)."}, {"front": "Why are leaderboards considered a mixed blessing for LLM evaluation?", "back": "Leaderboards incentivize benchmark overfitting, discourage publication of negative results, and create a race for peak scores rather than robust capability improvements. They also amplify contamination issues as models are explicitly trained to improve on known benchmarks."}, {"front": "What is the relationship between benchmark performance and real-world task performance?", "back": "Benchmark performance is weakly correlated with real-world performance. High benchmark scores do not guarantee good deployment outcomes, as benchmarks measure narrow, controlled tasks while real-world use involves open-ended, context-dependent scenarios."}]'></div>


