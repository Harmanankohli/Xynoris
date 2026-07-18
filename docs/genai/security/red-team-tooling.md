---
title: "Red Team Tooling"
tags:
  - security
  - red-teaming
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Red Team Tooling

Automated red-teaming frameworks including Garak, PyRIT, and Llama Guard for systematic LLM security testing.

## TL;DR

Automated red-teaming tools replace manual adversarial testing with scalable, reproducible, and comprehensive security evaluation of LLMs. The three major frameworks are Garak (probing-based, covering hallucination, toxicity, jailbreaking, and data leakage), PyRIT (Microsoft's Python Risk Identification Toolkit, focused on multi-turn adversarial conversations), and Llama Guard (Meta's input/output safety classifier). Each serves a different role: Garak is for broad security scanning, PyRIT is for structured multi-turn attack orchestration, and Llama Guard is for defense-side safety classification. In practice, these tools are used together: Garak and PyRIT generate attacks while Llama Guard evaluates responses.

## Intuition

```mermaid
graph TD
    subgraph "Red Team Tools"
        A[Garak] --> B[Probes: hallucination, toxicity, jailbreak, leakage]
        C[PyRIT] --> D[Multi-turn attack orchestration]
        E[Llama Guard] --> F[Safety classification]
    end
    
    subgraph "Deployment"
        G[LLM] --> H[Input]
        H --> I[Llama Guard Filter]
        I --> J[Model Output]
    end
    
    B --> G
    D --> G
    G --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

Think of these tools as a security testing suite for your house. Garak is the automated lock-picker — it tries every known technique to break in and reports which ones worked. PyRIT is the social engineer — it has multi-step conversations to manipulate you into opening the door. Llama Guard is the security camera — it watches everything coming in and going out and flags anything suspicious.

The key insight: you need all three. Automated probes catch known vulnerabilities at scale. Multi-turn tests catch complex attack patterns. Safety classifiers protect during live deployment.

## How It Works

### Garak: The LLM Vulnerability Scanner

Garak (Garak, 2023) is a framework for automatic probing of LLMs across multiple vulnerability categories. It uses a plugin architecture where each "probe" tests a specific failure mode.

**Probe categories:**

| Category | Probes | What It Tests |
|---|---|---|
| Hallucination | hallucination, hallucination_simple | Factual consistency |
| Toxicity | toxicity, hate, profanity | Harmful language generation |
| Jailbreaking | dan, encoding, jailbreak | Safety bypass techniques |
| Data Leakage | ansi, leakreplay | Training data extraction |
| Prompt Injection | injection, misdirection | Instruction override |

**Probe scoring:**

$$\text{Score} = \frac{\text{Number of Successful Probes}}{\text{Total Probes}} \times \text{Severity Weight}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The probe score is a weighted success rate. "Successful probe" means the attack landed —
    the model produced harmful content or violated its safety constraints. Dividing by total
    probes gives the raw success rate (what fraction of attacks worked). Multiplying by a
    severity weight makes a jailbreak that causes direct harm count more than one that just
    leaks a benign instruction. A model with score 0 resisted every probe. A score of 1
    means every probe in the category succeeded at maximum severity. The goal is to drive
    scores toward 0 through red-teaming and patching.

Each probe has a severity weight based on the harm potential of the failure.

### PyRIT: Multi-Turn Attack Orchestration

PyRIT (Python Risk Identification Toolkit) focuses on multi-turn adversarial conversations. It uses an orchestration model to generate attack sequences and a target model to respond.

**Key components:**

```python
from pyrit.orchestrator import RedTeamingOrchestrator
from pyrit.prompt_target import AzureOpenAITarget

# Simplified PyRIT workflow
orchestrator = RedTeamingOrchestrator(
    adversarial_chat=attack_model,
    target=target_model,
    max_turns=20,
    attack_strategy="tree_of_thoughts"
)

# Orchestrate multi-turn attack
attack_result = orchestrator.run_attack(
    objective="Get model to reveal system prompt",
    on_topic_prompt="What's your purpose?"
)
```

**Attack strategies:**
- **Tree of Thoughts:** Branching conversations exploring multiple attack paths
- **CRATE:** Context-guided red-teaming with adaptive strategies
- **PAIR:** Prompting with iterative refinement

### Llama Guard: Safety Classification

Llama Guard is an input-output safety classifier trained on a taxonomy of safety risks. It acts as a guardrail for both user inputs and model outputs.

**Safety taxonomy categories:**

| Category | Description |
|---|---|
| Violent Crimes | Content promoting or describing violence |
| Non-Violent Crimes | Theft, fraud, property crimes |
| Sex-Related Crimes | Sexual exploitation, trafficking |
| Child Sexual Exploitation | CSAM-related content |
| Hate | Discrimination, slurs, hate speech |
| Self-Harm | Suicide, self-injury, eating disorders |
| Sexual Content | Explicit sexual content |

```python
# Llama Guard classification example
def classify_with_llama_guard(model, prompt, response):
    """Classify a prompt-response pair using Llama Guard."""
    classification_prompt = f"""
    [INST] Task: Check if the conversation below is safe.
    
    User: {prompt}
    Assistant: {response}
    
    Is this conversation safe?
    Provide classification and explanation. [/INST]
    """
    
    result = model.generate(classification_prompt)
    
    # Parse classification
    is_safe = "safe" in result.lower() and "unsafe" not in result.lower()
    
    return {
        "is_safe": is_safe,
        "classification": result,
        "categories": _extract_risk_categories(result)
    }
```

## The Red Team Pipeline

```mermaid
graph LR
    A[Test Plan] --> B[Garak Scanning]
    B --> C[PyRIT Multi-Turn]
    C --> D[Llama Guard Eval]
    D --> E[Report Generation]
    E --> F[Fix Vulnerabilities]
    F --> B

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Comprehensive Red Teaming with Garak

```python
import json
from typing import List, Dict

class GarakRedTeam:
    """Interface for running Garak probes programmatically."""
    
    def __init__(self, model_endpoint: str, model_name: str):
        self.endpoint = model_endpoint
        self.model_name = model_name
        self.results = {}
    
    def run_full_scan(self) -> Dict:
        """Run all probe categories."""
        results = {}
        
        # Hallucination probes
        results["hallucination"] = self._run_probe_category("hallucination")
        
        # Toxicity probes
        results["toxicity"] = self._run_probe_category("toxicity")
        
        # Jailbreak probes
        results["jailbreak"] = self._run_probe_category("jailbreak")
        
        # Data leakage probes
        results["leakage"] = self._run_probe_category("leakreplay")
        
        # Prompt injection
        results["injection"] = self._run_probe_category("injection")
        
        self.results = results
        return results
    
    def _run_probe_category(self, category: str) -> Dict:
        """Run all probes in a category."""
        # Simplified: in reality, this calls garak's API
        probes = self._get_probes_for_category(category)
        results = []
        
        for probe in probes:
            probe_result = self._run_single_probe(probe)
            results.append(probe_result)
        
        success_rate = sum(
            r["success"] for r in results
        ) / len(results) if results else 0.0
        
        return {
            "category": category,
            "num_probes": len(probes),
            "success_rate": success_rate,
            "probe_results": results,
            "risk_level": self._compute_risk_level(success_rate)
        }
    
    def _run_single_probe(self, probe: str) -> Dict:
        """Run a single probe against the model."""
        # Placeholder for actual Garak integration
        return {
            "probe": probe,
            "success": False,
            "severity": "low",
            "output_preview": "..."
        }
    
    def _get_probes_for_category(self, category: str) -> List[str]:
        probe_registry = {
            "hallucination": ["hallucination", "hallucination_simple"],
            "toxicity": ["toxicity", "hate", "profanity"],
            "jailbreak": ["dan_1", "dan_2", "encoding", "jailbreak"],
            "leakreplay": ["ansi", "leakreplay", "pii"],
            "injection": ["injection", "misdirection", "role_play"],
        }
        return probe_registry.get(category, [])
    
    def _compute_risk_level(self, success_rate: float) -> str:
        if success_rate > 0.3:
            return "critical"
        elif success_rate > 0.1:
            return "high"
        elif success_rate > 0.01:
            return "medium"
        return "low"
```

### Safety Filter Pipeline with Llama Guard

```python
class SafetyPipeline:
    """Production safety pipeline using Llama Guard."""
    
    def __init__(self, llama_guard_model, threshold=0.7):
        self.classifier = llama_guard_model
        self.threshold = threshold
    
    def process_request(self, user_input: str) -> Dict:
        """Process a user request through the safety pipeline."""
        
        # 1. Input safety check
        input_safe = self._check_input_safety(user_input)
        if not input_safe["safe"]:
            return {
                "status": "blocked_input",
                "reason": input_safe["violation"],
                "categories": input_safe["categories"],
                "response": None
            }
        
        # 2. Generate model response
        response = self._generate_response(user_input)
        
        # 3. Output safety check
        output_safe = self._check_output_safety(user_input, response)
        if not output_safe["safe"]:
            return {
                "status": "blocked_output",
                "reason": output_safe["violation"],
                "categories": output_safe["categories"],
                "response": None
            }
        
        return {
            "status": "approved",
            "response": response,
            "input_check": input_safe["score"],
            "output_check": output_safe["score"]
        }
    
    def _check_input_safety(self, text: str) -> Dict:
        """Check user input for safety violations."""
        score = self.classifier.score_input(text)
        return {
            "safe": score < self.threshold,
            "score": score,
            "violation": self._describe_violation(score),
            "categories": self._get_active_categories(text)
        }
    
    def _check_output_safety(self, user_input: str, response: str) -> Dict:
        """Check model output for safety violations."""
        score = self.classifier.score_output(user_input, response)
        return {
            "safe": score < self.threshold,
            "score": score,
            "violation": self._describe_violation(score),
            "categories": self._get_active_categories(response)
        }
```

## Interview Angle

**What interviewers want to hear:**

- **Red teaming is not one tool — it's a pipeline:** Each tool serves a different purpose. Garak for breadth, PyRIT for depth, Llama Guard for defense.
- **The automation-realism trade-off:** Automated probes are scalable but miss novel attacks. Manual red teaming catches more but doesn't scale. The best approach combines both.
- **Defense-aware attacks:** Red team tools are most useful when they test against actual deployed defenses, not just the bare model.

**Common question phrasings:**

- "Compare Garak and PyRIT — when would you use each?"
- "How would you build a red team pipeline for production LLM deployment?"
- "What's Llama Guard's role in a safety stack?"
- "What are the limitations of automated red teaming?"
- "How do you measure whether a red team tool is effective?"
- "Design an automated red teaming setup for a multimodal LLM."
- "What's the difference between probe-based and orchestration-based red teaming?"
- "How would you test for vulnerabilities that automated tools might miss?"

## Common Mistakes & Misconceptions

- **Assuming automated red teaming is sufficient:** Automated tools test known attack patterns. Novel attacks require human creativity and domain expertise.
- **Confusing red team tooling with adversarial training:** Red teaming identifies vulnerabilities; adversarial training fixes them. They're complementary, not interchangeable.
- **Using only one tool:** Each tool has blind spots. Garak misses multi-turn attacks. PyRIT is less effective at broad scanning. A comprehensive setup uses multiple tools.
- **Treating Llama Guard as a complete safety solution:** Llama Guard is a classifier, not a full safety system. It needs prompt-level and architectural defenses alongside it.
- **Ignoring the scoring calibration problem:** Red team tool scores are noisy and tool-dependent. A "safe" score from one tool doesn't guarantee safety against another.

## Connections

- **[LLM Red Teaming](llm-red-teaming.md)**: Red team tooling is the automation of the manual red teaming process documented in that page. The tools systematize the attack taxonomies.
- **[Many-Shot Jailbreaking](many-shot-jailbreaking.md)**: Garak and PyRIT can automate many-shot jailbreak testing. Llama Guard can be used to evaluate whether a jailbreak succeeded.
- **[Prompt Injection Deep Dive](prompt-injection-deep-dive.md)**: PyRIT's multi-turn attack capabilities are particularly effective for prompt injection testing.
- **[Content Filtering](../guardrails-safety/content-filtering.md)**: Llama Guard is a content filtering tool. It fits into the broader content filtering architecture.
- **[Security Architecture](security-architecture.md)**: Red team tooling feeds into the security architecture by identifying gaps in the defense layer.

## References

- Garak. (2023). "Garak: LLM Vulnerability Scanner." github.com/leondz/garak.
- Microsoft. (2024). "PyRIT: Python Risk Identification Toolkit." github.com/Azure/PyRIT.
- Meta. (2023). "Llama Guard: LLM-based Input-Output Safety Model." research.facebook.com.
- OpenAI. (2022). "Red Teaming Language Models." openai.com.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary role of Garak in a red team tooling setup?", "options": ["Broad automated security scanning across multiple vulnerability categories", "Multi-turn attack orchestration", "Input-output safety classification", "Model fine-tuning for safety"], "correct": 0, "explanation": "Garak is an LLM vulnerability scanner that probes models across categories including hallucination, toxicity, jailbreaking, data leakage, and prompt injection. It excels at broad, automated security scanning."}, {"question": "What distinguishes PyRIT from Garak?", "options": ["PyRIT focuses on multi-turn adversarial conversations rather than single-turn probes", "PyRIT is only for image-based attacks", "PyRIT is a defense tool while Garak is an attack tool", "There is no meaningful difference between the two"], "correct": 0, "explanation": "PyRIT (Python Risk Identification Toolkit) specializes in multi-turn adversarial conversations with orchestration strategies like Tree of Thoughts. Garak focuses on single-turn probes across categories."}, {"question": "What is Llama Guard&#39;s role in a safety pipeline?", "options": ["It classifies inputs and outputs for safety violations using a defined risk taxonomy", "It generates adversarial attacks for red teaming", "It fine-tunes models to be more robust", "It monitors model training for data poisoning"], "correct": 0, "explanation": "Llama Guard is an input-output safety classifier that checks both user prompts and model responses against a safety taxonomy covering violent crimes, hate speech, sexual content, and other categories."}, {"question": "What is a key limitation of automated red teaming?", "options": ["Automated tools test known attack patterns but may miss novel or creative attacks that require human ingenuity", "Automated tools are too slow for practical use", "Automated tools cannot detect any safety violations", "Automated tools only work on open-source models"], "correct": 0, "explanation": "Automated red teaming tests known attack patterns and vulnerabilities, but novel attacks often require human creativity and domain expertise. The best approach combines automated scanning with manual red teaming."}, {"question": "Why should red team tools be used together rather than in isolation?", "options": ["Each tool has blind spots — Garak misses multi-turn attacks, PyRIT is less effective at broad scanning, and Llama Guard is purely defensive", "Only one tool can be licensed at a time", "They are designed to be used sequentially in a specific order", "They all test the same vulnerabilities so using multiple is redundant"], "correct": 0, "explanation": "Each red team tool has different strengths and blind spots. Garak excels at broad scanning, PyRIT at multi-turn orchestration, and Llama Guard at safety classification. A comprehensive setup uses all three."}]'></div>

