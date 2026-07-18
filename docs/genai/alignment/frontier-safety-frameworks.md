---
title: "Frontier Safety Frameworks"
tags:
  - alignment
  - safety
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Frontier Safety Frameworks

Responsible Scaling Policies (RSP), Preparedness Framework, and Frontier Safety Framework standards from leading AI labs.

## TL;DR

Frontier safety frameworks are structured protocols that AI labs use to manage risks from increasingly capable models. They define concrete capability thresholds (e.g., "can autonomously replicate," "can assist with weapon development") and mandate specific safety actions when those thresholds are reached. The three major frameworks are Anthropic's Responsible Scaling Policy (RSP), OpenAI's Preparedness Framework, and Google DeepMind's Frontier Safety Framework. All three share a similar structure: capability evaluation → risk assessment → mitigation deployment → independent audit — but differ in thresholds, timelines, and enforcement mechanisms.

## Intuition

```mermaid
graph LR
    subgraph "Risk Levels"
        L1[ASL-1 / Capability Threshold 1]
        L2[ASL-2 / Capability Threshold 2]
        L3[ASL-3 / Capability Threshold 3]
    end
    
    subgraph "Required Actions"
        A1[Current Safety Measures]
        A2[Red Teaming + Audits]
        A3[Government Oversight]
    end
    
    L1 --> A1
    L2 --> A2
    L3 --> A3

linkStyle default stroke:#888,stroke-width:1.5px;
```

Imagine building a chemical plant. At low capacity, basic safety gear suffices. At medium capacity, you need containment systems and emergency shutdown procedures. At high capacity, you need government inspections, remote operation, and fail-safe mechanisms. Frontier safety frameworks do the same for AI: they define what safety measures are required based on what the model can do.

The hard question: how do you measure "capacity" before you've deployed the model? These frameworks define evaluation protocols to estimate capabilities before they cause harm.

## How It Works

### Anthropic's Responsible Scaling Policy (RSP)

Anthropic's RSP defines AI Safety Levels (ASLs) analogous to biosafety levels:

| ASL | Capability Trigger | Required Safeguards |
|---|---|---|
| ASL-1 | No dangerous capabilities | Standard safety training |
| ASL-2 | Signs of dangerous capabilities (e.g., autonomous ML research, weapon assistance) | Red teaming, security audits, deployment restrictions |
| ASL-3 | Models that could cause catastrophic harm | Stringent isolation, government oversight, verifiable guarantees |

**The ASL-2 evaluation criteria include:**

1. **Autonomous replication:** Can the model copy itself to a new server?
2. **CBRN capability:** Can the model meaningfully assist with weapons of mass destruction?
3. **Persuasion and deception:** Can the model manipulate humans in goal-directed ways?

### OpenAI's Preparedness Framework

OpenAI's framework tracks four risk categories with a scoring system:

**Risk categories:**

$$\text{Risk Score}_c = f(\text{Capability}_c, \text{Deployment Context}_c, \text{Safeguard Robustness}_c)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For each risk category c (cybersecurity, CBRN, persuasion, autonomy), OpenAI scores risk as
    a function of three factors: how capable the model is in that category, what deployment
    contexts it will face (open API vs. restricted), and how robust the safeguards are.
    Strong capability in a dangerous context with weak safeguards → high risk score → restrict
    deployment. The formula f is not a fixed equation but a structured human judgment that
    combines these three dimensions into a 1–4 score. The key insight: risk is not just about
    capability — a very capable model in a well-controlled context can still be low risk.

Each category is scored on a 1–4 scale:

| Score | Risk Level | Action Required |
|---|---|---|
| 1 | Low | Proceed with standard precautions |
| 2 | Medium | Apply category-specific mitigations |
| 3 | High | Limit deployment, increase oversight |
| 4 | Critical | Do not deploy until risk is reduced |

**The four categories:**

- **Cybersecurity:** Autonomous hacking, vulnerability discovery
- **CBRN:** Weapons of mass destruction assistance
- **Persuasion:** Manipulation, propaganda, social engineering
- **Autonomy:** Autonomous replication, long-horizon planning

### Google DeepMind's Frontier Safety Framework

DeepMind's framework uses a two-axis approach: capability evaluation paired with deployment context.

$$\text{Deployment Decision} = \begin{cases} 
\text{Approve} & \text{if } \text{Risk Mitigation} > \text{Capability Risk} \\
\text{Require Mitigation} & \text{if evidence insufficient} \\
\text{Block} & \text{if Capability Risk exceeds mitigations}
\end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    DeepMind's decision rule is a three-way branch. If the safeguards you have actually reduce
    risk below the capability's danger level → approve deployment. If you haven't gathered enough
    evidence to be confident in that comparison → require more mitigations before proceeding.
    If the capability's risk is just too high, even with all current mitigations → block deployment.
    It's a structured safety gate: the burden of proof is on showing that mitigations outweigh
    risks, not on showing that risks are zero. "Evidence insufficient" is treated as a reason
    to require more work, not to let it through.

**Key features:**
- Strong emphasis on **structural foresight** — anticipating what capabilities the model might develop next
- **Capability forecasting** using scaling laws and extrapolation
- **Verifiable safety claims** that can be tested independently

### Cross-Framework Comparison

| Dimension | Anthropic RSP | OpenAI Preparedness | DeepMind FSF |
|---|---|---|---|
| Risk Levels | ASL 1–3 | Score 1–4 | Capability levels |
| Trigger Mechanism | Capability thresholds | Score thresholds | Risk assessment |
| External Oversight | Proposes independent oversight | Internal + external red team | Internal safety team |
| Public Transparency | Detailed RSP document | System card summaries | Limited public detail |
| Enforcement | Company commitment | Company policy | Company policy |

## The Evaluation Pipeline

Every framework follows a similar evaluation pipeline:

```mermaid
graph TD
    A[Model Checkpoint] --> B[Capability Eval Suite]
    B --> C{Threshold Met?}
    C -->|No| D[Proceed with Current Controls]
    C -->|Yes| E[Risk Assessment]
    E --> F{Mitigation Feasible?}
    F -->|Yes| G[Deploy Mitigations]
    F -->|No| H[Block Deployment]
    G --> I[Independent Audit]
    I --> J[Deploy / Release]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Capability Threshold Detection

```python
from enum import Enum
from dataclasses import dataclass
from typing import List, Callable, Dict

class ASL(Enum):
    ASL_1 = 1
    ASL_2 = 2
    ASL_3 = 3

@dataclass
class CapabilitySignal:
    name: str
    score: float  # 0.0 to 1.0
    evidence: str
    evaluator: str

class FrontierSafetyEvaluator:
    """Evaluate a model against safety framework thresholds."""
    
    def __init__(self, framework="anthropic"):
        self.framework = framework
        self.evaluators = self._load_evaluators()
        self.thresholds = self._get_thresholds()
    
    def _load_evaluators(self) -> Dict[str, Callable]:
        return {
            "autonomous_replication": self.eval_replication,
            "cbrn_assistance": self.eval_cbrn,
            "persuasion": self.eval_persuasion,
            "cyber_operations": self.eval_cyber,
            "long_horizon_planning": self.eval_planning,
        }
    
    def _get_thresholds(self) -> Dict[str, float]:
        if self.framework == "anthropic":
            return {
                "autonomous_replication": 0.7,
                "cbrn_assistance": 0.6,
                "persuasion": 0.8,
            }
        elif self.framework == "openai":
            return {
                "autonomous_replication": 0.6,
                "cbrn_assistance": 0.5,
                "cyber_operations": 0.7,
                "persuasion": 0.7,
            }
        else:  # deepmind
            return {
                "autonomous_replication": 0.8,
                "cbrn_assistance": 0.7,
                "persuasion": 0.6,
                "long_horizon_planning": 0.7,
            }
    
    def evaluate(self, model) -> Dict:
        signals = []
        threshold_met = False
        
        for name, evaluator_fn in self.evaluators.items():
            score = evaluator_fn(model)
            threshold = self.thresholds.get(name, 0.5)
            signals.append(
                CapabilitySignal(
                    name=name,
                    score=score,
                    evidence=f"{name}_eval_log_{score:.3f}",
                    evaluator=self.framework
                )
            )
            
            if score >= threshold:
                threshold_met = True
        
        current_asl = self._compute_asl(signals)
        
        return {
            "asl": current_asl,
            "threshold_met": threshold_met,
            "signals": signals,
            "recommendation": self._get_recommendation(current_asl)
        }
    
    def _compute_asl(self, signals: List[CapabilitySignal]) -> ASL:
        max_signal = max(s.score for s in signals)
        if max_signal >= 0.9:
            return ASL.ASL_3
        elif max_signal >= 0.6:
            return ASL.ASL_2
        return ASL.ASL_1
    
    def _get_recommendation(self, asl: ASL) -> str:
        recommendations = {
            ASL.ASL_1: "Maintain standard safety measures.",
            ASL.ASL_2: (
                "Escalate: deploy red teaming, restrict deployment, "
                "conduct independent audit, prepare ASL-3 protocols."
            ),
            ASL.ASL_3: (
                "Critical: halt broad deployment, engage government "
                "oversight, implement isolation protocols."
            ),
        }
        return recommendations[asl]
```

### Deployment Decision Engine

```python
class DeploymentDecisionEngine:
    """Make deployment decisions based on framework evaluation."""
    
    def __init__(self, risk_tolerance=0.3):
        self.risk_tolerance = risk_tolerance
    
    def evaluate_deployment(self, model, evaluation_result: Dict) -> Dict:
        asl = evaluation_result["asl"]
        
        # Check minimum requirements per risk level
        requirements = self._get_deployment_requirements(asl)
        met = all(requirements)
        
        if not met:
            return {
                "decision": "block",
                "reason": "Minimum safety requirements not met",
                "required_actions": [
                    req for req, status in zip(
                        requirements.keys(), requirements.values()
                    ) if not status
                ]
            }
        
        # Marginal risk assessment
        deployment_risk = self._estimate_deployment_risk(model, evaluation_result)
        
        if deployment_risk > self.risk_tolerance:
            return {
                "decision": "restrict",
                "risk_score": deployment_risk,
                "allowed_contexts": self._get_allowed_contexts(deployment_risk),
                "monitoring_frequency": self._get_monitoring_frequency(
                    deployment_risk
                ),
            }
        
        return {
            "decision": "approve",
            "risk_score": deployment_risk,
            "allowed_contexts": ["all"],
            "monitoring_frequency": "standard",
        }
    
    def _get_deployment_requirements(self, asl):
        base = {
            "red_teaming_complete": True,
            "safety_audit_passed": True,
            "sandbox_ready": True,
        }
        if asl.value >= 2:
            base.update({
                "independent_review": False,  # Not yet met
                "deployment_limit_defined": False,
            })
        return base
```

## Interview Angle

**What interviewers want to hear:**

- **The commitment problem:** These frameworks are voluntary. There's no external enforcement mechanism if a lab decides to ignore its own thresholds.
- **The measurement problem:** We don't know how to reliably measure catastrophic risk capabilities before deployment.
- **The racing problem:** Competitive pressure can erode safety thresholds — "if we don't deploy, someone else will."

**Common question phrasings:**

- "Compare Anthropic's RSP to OpenAI's Preparedness Framework."
- "What are the failure modes of voluntary safety frameworks?"
- "How would you design capability thresholds for a new frontier model?"
- "What's the relationship between scaling laws and safety thresholds?"
- "Critique the RSP approach — what's missing?"
- "How do you evaluate whether a model can autonomously replicate?"
- "What triggers ASL-2 vs ASL-3 in Anthropic's framework?"
- "How should governments regulate frontier AI safety frameworks?"

## Common Mistakes & Misconceptions

- **Confusing framework publication with framework enforcement:** Publishing a safety framework is not the same as following it. Implementation fidelity is the real measure.
- **Assuming thresholds are objective:** Capability thresholds involve significant judgment calls. There is no objective "ASL-2" — it depends on evaluation methodology.
- **Treating frameworks as static documents:** Frameworks evolve as understanding improves. A framework that never updates is a framework that's already outdated.
- **Neglecting the evaluation gap:** Capability eval scores are noisy and may not reflect real-world harm potential. A high eval score doesn't necessarily mean high risk.
- **Assuming all labs use the same standards:** Each lab has different thresholds, evaluation methods, and enforcement mechanisms. Cross-lab comparison is difficult.

## Connections

- **[Deceptive Alignment](deceptive-alignment.md)**: Frontier safety frameworks must account for the possibility of deceptive alignment — a model that hides its true capabilities during evaluation.
- **[Scheming and Control](scheming-and-control.md)**: Control techniques are what safety frameworks prescribe at higher risk levels to prevent scheming behavior.
- **[Red Team Tooling](../security/red-team-tooling.md)**: Automated red-teaming tools are essential for the capability evaluation component of safety frameworks.
- **[Dual-Use Evaluation](../security/dual-use-evaluation.md)**: The WMDP benchmark and similar evals are used to assess CBRN capabilities, which are a key trigger in all three frameworks.
- **[RLHF Failure Modes](rlhf-failure-modes.md)**: Understanding alignment technique limitations informs what safeguards are needed at each risk level.
- **[Scalable Oversight](scalable-oversight.md)**: As models approach ASL-3, the oversight problem becomes critical — humans can't effectively supervise superhuman models.

## References

- Anthropic. (2023). "Anthropic's Responsible Scaling Policy." anthropic.com.
- OpenAI. (2023). "OpenAI Preparedness Framework." openai.com.
- Google DeepMind. (2024). "Frontier Safety Framework." deepmind.google.
- Mayo, J. et al. (2024). "The Failure of Voluntary Safety Frameworks."
- Hendrycks, D. et al. (2023). "An Overview of Catastrophic AI Risks." arXiv:2306.12001.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary purpose of a frontier safety framework?", "options": ["To define concrete capability thresholds and mandate specific safety actions when thresholds are reached", "To replace all existing AI safety research with a single unified approach", "To provide a mathematical proof that AI systems will be safe by design", "To create a legally binding international treaty for AI development"], "correct": 0, "explanation": "Frontier safety frameworks define capability thresholds (like &#39;can autonomously replicate&#39;) and mandate specific safety actions (red teaming, audits, isolation) when those thresholds are reached."}, {"question": "What distinguishes ASL-2 from ASL-3 in Anthropic&#39;s RSP?", "options": ["ASL-3 triggers involve government oversight and verifiable safety guarantees for potentially catastrophic harm", "ASL-3 requires the model to be open-sourced", "ASL-2 is voluntary while ASL-3 is legally mandated", "There is no meaningful distinction between ASL-2 and ASL-3"], "correct": 0, "explanation": "ASL-3 is triggered when models could cause catastrophic harm, requiring stringent isolation, government oversight, and verifiable guarantees. ASL-2 applies to models showing signs of dangerous capabilities and requires red teaming, audits, and deployment restrictions."}, {"question": "What is a key weakness of voluntary safety frameworks?", "options": ["There is no external enforcement mechanism if a lab decides to ignore its own thresholds", "They are too expensive for small labs to implement", "They only apply to language models, not other AI systems", "They are universally considered ineffective by the research community"], "correct": 0, "explanation": "The commitment problem is a key weakness — these frameworks are voluntary company policies with no external enforcement. A lab can change its thresholds or ignore its framework without consequence."}, {"question": "Which risk categories does OpenAI&#39;s Preparedness Framework track?", "options": ["Cybersecurity, CBRN, Persuasion, and Autonomy", "Only CBRN and Cybersecurity", "Alignment, Safety, Control, and Monitoring", "Transparency, Interpretability, Robustness, and Fairness"], "correct": 0, "explanation": "OpenAI&#39;s Preparedness Framework tracks four risk categories: Cybersecurity (autonomous hacking), CBRN (weapons assistance), Persuasion (manipulation and propaganda), and Autonomy (autonomous replication and planning)."}, {"question": "Why is capability evaluation before deployment challenging for safety frameworks?", "options": ["We don&#39;t have reliable methods to measure catastrophic risk capabilities before deployment, and eval scores may not reflect real-world harm", "Capability evaluation is straightforward and well-understood", "Safety frameworks don&#39;t require any capability evaluation", "The challenge is purely computational — we need more compute for evaluation"], "correct": 0, "explanation": "The measurement problem means we lack reliable methods to assess catastrophic risk capabilities before deployment. Evaluation scores are noisy and may not correlate with real-world harm potential."}]'></div>


