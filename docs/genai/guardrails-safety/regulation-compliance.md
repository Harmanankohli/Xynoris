---
title: Regulation and Compliance
tags:
  - genai
  - guardrails-safety
  - regulation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Regulation and Compliance

The evolving regulatory landscape for AI systems — from the EU AI Act to NIST AI RMF — and how to build LLM applications that meet legal and compliance requirements.

???+ eli5 "🧸 Explain Like I'm 5"
    AI regulation is like food safety laws for software. You don't need government approval to ship an AI model, but you must document what it does, label its limitations, classify its risk level, and be accountable if it causes harm. The EU AI Act is the strictest: it ranks AI systems by risk (low, medium, high), and the higher the risk, the more oversight is required — just like how drugs require clinical trials but vitamins don't.

## TL;DR

AI regulation is rapidly materializing. The EU AI Act (2024) classifies AI systems by risk level, with LLMs as General-Purpose AI (GPAI) subject to transparency requirements and, for high-risk models, additional obligations. The NIST AI Risk Management Framework provides a voluntary US standard for managing AI risks. ISO 42001 is the emerging international standard for AI management systems. Compliance requires: risk assessments, model cards/system cards documenting capabilities and limitations, responsible disclosure of vulnerabilities, and data governance. The key challenge is building systems that are compliant today while remaining adaptable as regulations evolve.

## Intuition

Think of AI regulation like food safety regulation. You don't need to prove a new ingredient is "safe" before selling it — but you do need to document what's in it, label allergens, follow hygiene standards, and recall products if they cause harm. AI regulation is following the same pattern: transparency (what's in the model?), accountability (who's responsible?), and risk management (what could go wrong?).

The challenge is that AI systems are more complex than food. A model's "ingredients" (training data) are billions of documents. Its "behavior" (outputs) is unpredictable. And its "harm" (bias, misinformation, privacy violations) is often subtle and delayed. Regulation tries to impose structure on this chaos.

## How It Works

### Regulatory Landscape Overview

```mermaid
graph TD
    A[AI Regulation] --> B[EU AI Act]
    A --> C[NIST AI RMF]
    A --> D[ISO 42001]
    A --> E[National Laws]

    B --> B1[Risk Tiers]
    B --> B2[GPAI Requirements]
    B --> B3[Prohibited Practices]

    C --> C1[Govern]
    C --> C2[Map]
    C --> C3[Measure]
    C --> C4[Manage]

    D --> D1[AI Management System]
    D --> D2[Risk Assessment]
    D --> D3[Continuous Improvement]

    E --> E1["US: Executive Order"]
    E --> E2["China: AI Regulations"]
    E --> E3["UK: Pro-Innovation"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 1. EU AI Act

The world's first comprehensive AI regulation, enacted in 2024.

**Risk tiers:**

| Risk Level | Examples | Requirements |
|---|---|---|
| Unacceptable | Social scoring, real-time biometric surveillance | Banned |
| High-risk | Employment, credit scoring, law enforcement | Full compliance: risk management, data governance, transparency, human oversight |
| Limited | Chatbots, emotion recognition | Transparency obligations (disclose AI use) |
| Minimal | Spam filters, video games | No specific requirements |

**General-Purpose AI (GPAI) models:**

LLMs are classified as GPAI with specific obligations:

- **All GPAI**: Technical documentation, training data transparency, copyright compliance, downstream provider information
- **High-impact GPAI** (compute threshold >10^25 FLOPs): Additional obligations including adversarial testing, incident reporting, cybersecurity measures

```python
class EUAIActCompliance:
    """Checklist for EU AI Act compliance."""

    GPAI_REQUIREMENTS = [
        "technical_documentation",
        "training_data_summary",
        "copyright_compliance",
        "downstream_information",
    ]

    HIGH_IMPACT_ADDITIONAL = [
        "adversarial_testing",
        "incident_reporting",
        "cybersecurity_measures",
        "red_team_assessment",
    ]

    def assess(self, model_info: dict) -> dict:
        results = {"gpai": {}, "high_impact": {}}

        for req in self.GPAI_REQUIREMENTS:
            results["gpai"][req] = req in model_info.get("documentation", {})

        if model_info.get("compute_flops", 0) > 1e25:
            for req in self.HIGH_IMPACT_ADDITIONAL:
                results["high_impact"][req] = req in model_info.get("documentation", {})

        return results
```

### 2. NIST AI Risk Management Framework (AI RMF)

A voluntary US framework organized around four functions:

**Govern**: Establish organizational risk management culture, policies, and processes.

**Map**: Identify and document AI system context, purposes, and risks.

**Measure**: Quantify and assess AI risks using metrics and benchmarks.

**Manage**: Implement risk mitigation strategies and monitoring.

```mermaid
graph LR
    A[Govern] --> B[Map]
    B --> C[Measure]
    C --> D[Manage]
    D -->|Feedback| A

linkStyle default stroke:#888,stroke-width:1.5px;
```

**NIST AI RMF in practice:**
1. Document the AI system's intended use and limitations
2. Assess risks across fairness, safety, privacy, security
3. Define metrics and thresholds for acceptable risk
4. Implement monitoring and incident response

### 3. Model Cards and System Cards

**Model cards** (Mitchell et al., 2019) document a model's characteristics:

| Section | Content |
|---|---|
| Model details | Name, version, type, architecture |
| Intended use | Primary use cases, out-of-scope uses |
| Factors | Relevant factors (demographic, environmental) |
| Metrics | Evaluation metrics across dimensions |
| Evaluation data | Datasets used for evaluation |
| Training data | Data sources, preprocessing, known limitations |
| Ethical considerations | Known biases, potential harms |
| Recommendations | Appropriate use, limitations, caveats |

**System cards** extend model cards to the full system:

```python
@dataclass
class SystemCard:
    system_name: str
    components: list[dict]  # models, tools, guardrails
    intended_use: str
    known_limitations: list[str]
    risk_assessment: dict
    mitigation_measures: list[str]
    monitoring_plan: dict
    incident_response: dict
    responsible_disclosure: dict
```

### 4. Responsible Disclosure

When vulnerabilities are found in AI systems:

1. **Report privately** to the model owner/provider
2. **Allow time** for a fix before public disclosure (typically 90 days)
3. **Coordinate** on disclosure timing and content
4. **Document** the vulnerability and resolution for the community

**AI-specific disclosure considerations:**
- Jailbreak prompts that bypass safety training
- Memorization vulnerabilities exposing training data
- Bias discoveries that cause measurable harm
- Prompt injection vectors in production systems

### 5. ISO 42001

The international standard for AI management systems, published in 2023.

**Key requirements:**
- Establish an AI management system (AIMS)
- Conduct AI risk assessments
- Define AI policies and objectives
- Implement controls for AI development and deployment
- Monitor, measure, and continuously improve

**Relationship to other standards:**
- ISO 42001 provides the management system structure
- NIST AI RMF provides the risk management methodology
- Together they form a comprehensive compliance framework

## Code Implementation

### Compliance Assessment Tool

```python
from dataclasses import dataclass, field
from enum import Enum


class RiskLevel(Enum):
    UNACCEPTABLE = "unacceptable"
    HIGH = "high"
    LIMITED = "limited"
    MINIMAL = "minimal"


@dataclass
class ComplianceCheck:
    requirement: str
    status: str  # "compliant", "partial", "non_compliant", "not_applicable"
    evidence: str
    gaps: list[str] = field(default_factory=list)


class ComplianceAssessment:
    def __init__(self):
        self.checks: list[ComplianceCheck] = []

    def assess_eu_ai_act(self, system_info: dict) -> list[ComplianceCheck]:
        checks = []

        # Risk classification
        risk_level = self._classify_risk(system_info)
        checks.append(ComplianceCheck(
            requirement="Risk classification",
            status="compliant",
            evidence=f"Classified as {risk_level.value} risk",
        ))

        # Transparency requirements
        if risk_level in (RiskLevel.LIMITED, RiskLevel.HIGH):
            has_disclosure = system_info.get("ai_disclosure", False)
            checks.append(ComplianceCheck(
                requirement="AI disclosure to users",
                status="compliant" if has_disclosure else "non_compliant",
                evidence="System discloses AI use" if has_disclosure else "No AI disclosure",
                gaps=[] if has_disclosure else ["Add AI disclosure to user interface"],
            ))

        # Data governance for high-risk
        if risk_level == RiskLevel.HIGH:
            has_data_governance = system_info.get("data_governance", False)
            checks.append(ComplianceCheck(
                requirement="Data governance framework",
                status="compliant" if has_data_governance else "non_compliant",
                evidence="Data governance documented" if has_data_governance else "No data governance",
                gaps=[] if has_data_governance else ["Implement data governance framework"],
            ))

        self.checks.extend(checks)
        return checks

    def assess_nist_rmf(self, system_info: dict) -> list[ComplianceCheck]:
        checks = []

        # Govern function
        has_policy = system_info.get("ai_policy", False)
        checks.append(ComplianceCheck(
            requirement="NIST Govern: AI risk management policy",
            status="compliant" if has_policy else "non_compliant",
            evidence="AI policy exists" if has_policy else "No AI policy",
        ))

        # Map function
        has_risk_assessment = system_info.get("risk_assessment", False)
        checks.append(ComplianceCheck(
            requirement="NIST Map: Risk identification and assessment",
            status="compliant" if has_risk_assessment else "non_compliant",
            evidence="Risk assessment completed" if has_risk_assessment else "No risk assessment",
        ))

        # Measure function
        has_metrics = system_info.get("risk_metrics", False)
        checks.append(ComplianceCheck(
            requirement="NIST Measure: Risk metrics and monitoring",
            status="compliant" if has_metrics else "non_compliant",
            evidence="Risk metrics defined" if has_metrics else "No risk metrics",
        ))

        self.checks.extend(checks)
        return checks

    def _classify_risk(self, system_info: dict) -> RiskLevel:
        """Simple risk classification — consult legal counsel for actual classification."""
        use_case = system_info.get("use_case", "")
        high_risk_domains = ["employment", "credit", "law_enforcement", "healthcare"]
        if any(domain in use_case.lower() for domain in high_risk_domains):
            return RiskLevel.HIGH
        if system_info.get("chatbot", False):
            return RiskLevel.LIMITED
        return RiskLevel.MINIMAL
```

### Impact Assessment Template

```python
@dataclass
class ImpactAssessment:
    system_name: str
    purpose: str
    affected_groups: list[str]
    potential_harms: list[dict]
    mitigations: list[dict]
    residual_risks: list[dict]
    sign_off: dict

    def to_document(self) -> str:
        doc = f"# Impact Assessment: {self.system_name}\n\n"
        doc += f"## Purpose\n{self.purpose}\n\n"
        doc += "## Affected Groups\n"
        for group in self.affected_groups:
            doc += f"- {group}\n"
        doc += "\n## Potential Harms\n"
        for harm in self.potential_harms:
            doc += f"- **{harm['type']}**: {harm['description']} "
            doc += f"(severity: {harm['severity']}, likelihood: {harm['likelihood']})\n"
        doc += "\n## Mitigations\n"
        for mit in self.mitigations:
            doc += f"- **{mit['harm']}**: {mit['measure']} (effectiveness: {mit['effectiveness']})\n"
        doc += "\n## Residual Risks\n"
        for risk in self.residual_risks:
            doc += f"- {risk['description']} (accepted by: {risk['accepted_by']})\n"
        return doc
```

## Interview Angle

**What interviewers ask:**
- "How would you make an LLM application compliant with the EU AI Act?" — Classify the risk level, implement transparency (AI disclosure), document the system (model card, system card), conduct risk assessments, and establish data governance. For high-risk: add human oversight, incident reporting, and adversarial testing.
- "What's the difference between model cards and system cards?" — Model cards document a single model (training data, metrics, limitations). System cards document the full system (all components, guardrails, monitoring, incident response). Think of it as model card = ingredient list, system card = full product specification.
- "How do you handle responsible disclosure for AI vulnerabilities?" — Report privately to the model owner, allow 90 days for a fix, coordinate on public disclosure, and document the vulnerability for the community. AI-specific considerations: jailbreaks, memorization, bias, and prompt injection.

**What they look for:**
- Awareness that regulation is evolving — compliance today may not be compliance tomorrow
- Practical knowledge of documentation requirements (model cards, risk assessments)
- Understanding that compliance is a process, not a checkbox

## Common Follow-Up Questions

1. **How do you handle AI regulation across different jurisdictions?**

   Build to the strictest standard (usually EU AI Act) and adapt for local requirements. Maintain a regulatory matrix mapping requirements by jurisdiction.
2. **What about open-source models and regulation?**

   The EU AI Act has exemptions for open-source models, but not for high-risk applications. Open-source doesn't mean unregulated.
3. **How do you document model limitations effectively?**

   Be specific: "The model performs poorly on medical queries in languages other than English" is better than "The model may produce inaccurate information." Use evaluation data to quantify limitations.
4. **What's the role of human oversight in compliant systems?**

   For high-risk AI: humans must be able to understand, monitor, and override the system. This means explainability features, monitoring dashboards, and kill switches.

## Common Mistakes & Misconceptions

- **Treating compliance as a one-time project**: Regulations evolve. Build compliance as a continuous process with regular reviews, not a one-time checklist.
- **Documentation theater**: Creating model cards and risk assessments that nobody reads or acts on. Documentation must drive real decisions about deployment and risk mitigation.
- **Ignoring the supply chain**: If you use a third-party model (e.g., via API), you're responsible for how you use it, but the model provider has obligations too. Understand the shared responsibility model.
- **Confusing voluntary and mandatory frameworks**: NIST AI RMF is voluntary; EU AI Act is law. Don't treat them as interchangeable.
- **Over-relying on technical solutions**: Compliance requires organizational processes (governance, training, incident response), not just technical measures (guardrails, monitoring).

## Connections

- **[Copyright and Data Governance](copyright-data-governance.md)**: Training data transparency and copyright compliance are core EU AI Act requirements for GPAI models. Model cards must document data sources.
- **[Red Teaming](red-teaming.md)**: Adversarial testing is an EU AI Act requirement for high-impact GPAI models. Red team findings feed into risk assessments and incident reports.
- **[Bias and Fairness](bias-fairness.md)**: Fairness assessments are part of NIST AI RMF's "Measure" function and EU AI Act's high-risk requirements. Bias evaluation results belong in model cards.
- **[Content Filtering](content-filtering.md)**: Content filtering is a technical mitigation measure that demonstrates compliance with safety requirements. Document filter policies and effectiveness.
- **[Copyright & Data Governance](copyright-data-governance.md)**: Training data transparency and copyright compliance are core EU AI Act requirements for GPAI models — the copyright page covers the legal analysis behind these obligations.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Under the EU AI Act, what additional obligations apply to high-impact GPAI models (compute threshold >10^25 FLOPs) beyond the baseline GPAI requirements?", "options": ["They must be open-sourced and published on a public registry", "They require adversarial testing, incident reporting, cybersecurity measures, and red team assessment", "They are automatically classified as high-risk and banned from deployment", "They only need to comply with copyright laws and nothing else"], "correct": 1, "explanation": "High-impact GPAI models exceed the baseline transparency requirements and must additionally conduct adversarial testing, establish incident reporting mechanisms, implement cybersecurity measures, and perform red team assessments. This reflects the greater systemic risk these powerful models pose."}, {"question": "What is the key difference between NIST AI RMF and the EU AI Act in terms of compliance obligation?", "options": ["NIST applies to US companies only while the EU AI Act applies globally", "NIST is a voluntary framework providing risk management methodology, while the EU AI Act is binding law with enforceable requirements", "NIST focuses only on security while the EU AI Act covers all AI risks", "NIST requires model cards while the EU AI Act does not"], "correct": 1, "explanation": "NIST AI RMF is a voluntary US framework that provides structured risk management methodology through its Govern-Map-Measure-Manage functions. The EU AI Act is legally binding regulation with specific obligations, penalties, and enforcement mechanisms. Treating them as interchangeable is a common compliance mistake."}, {"question": "Why do system cards extend beyond model cards in AI compliance documentation?", "options": ["System cards are required by law while model cards are optional", "System cards document the full production system including all components, guardrails, monitoring, and incident response — not just a single model&#39;s characteristics", "System cards replace model cards entirely in modern compliance", "System cards focus only on training data provenance"], "correct": 1, "explanation": "A model card documents a single model&#39;s properties (training data, metrics, limitations). A system card extends this to the entire production system — including multiple models, tools, guardrails, monitoring plans, incident response procedures, and responsible disclosure policies. This holistic view is necessary because production risks arise from system interactions, not just individual models."}, {"question": "When a vulnerability is found in a production AI system, what is the standard responsible disclosure timeline and why?", "options": ["Immediately publish to warn users as fast as possible", "Report privately to the model owner and allow typically 90 days for a fix before public disclosure", "Wait indefinitely until the vendor confirms a fix exists", "Only disclose if the vulnerability causes measurable financial harm"], "correct": 1, "explanation": "Responsible disclosure follows a coordinated approach: report privately first, allow a reasonable window (typically 90 days) for the vendor to develop and deploy a fix, then coordinate on public disclosure timing. This balances user safety with giving vendors adequate time to patch, preventing attackers from exploiting publicly known unpatched vulnerabilities."}, {"question": "How should an organization handle AI regulation compliance across multiple jurisdictions like the EU, US, and China?", "options": ["Comply only with local regulations in each country of operation", "Build to the strictest standard (typically the EU AI Act) and adapt for local requirements, maintaining a regulatory matrix", "Wait for harmonized international standards before taking any action", "Delegate all compliance responsibility to the model provider when using third-party APIs"], "correct": 1, "explanation": "Building to the strictest standard simplifies compliance across jurisdictions since meeting the EU AI Act&#39;s requirements generally satisfies less stringent regulations elsewhere. A regulatory matrix mapping specific requirements by jurisdiction helps identify gaps and local adaptations needed. This approach also future-proofs against tightening regulations."}]'></div>
<div class="flashcard-deck" data-deck-id="regulation-compliance" data-cards='[{"front": "Under the EU AI Act, what additional obligations apply to high-impact GPAI models?", "back": "Beyond baseline GPAI requirements, they require adversarial testing, incident reporting, cybersecurity measures, and red team assessment due to their greater systemic risk."}, {"front": "What is the key difference between NIST AI RMF and the EU AI Act?", "back": "NIST is a voluntary framework providing risk management methodology. The EU AI Act is binding law with enforceable requirements, penalties, and compliance obligations."}, {"front": "Why do system cards extend beyond model cards?", "back": "System cards document the full production system including all components, guardrails, monitoring, and incident response. Model cards document only a single model's characteristics."}, {"front": "What are the four risk tiers under the EU AI Act?", "back": "Unacceptable (banned, e.g., social scoring), High-risk (full compliance needed), Limited (transparency obligations), and Minimal (no specific requirements)."}, {"front": "What is the role of human oversight in high-risk AI systems?", "back": "Humans must be able to understand, monitor, and override the system. This requires explainability features, monitoring dashboards, and kill switches."}, {"front": "What is the biggest compliance mistake organizations make?", "back": "Treating compliance as a one-time project. Regulations evolve \u2014 build compliance as a continuous process with regular reviews, not a one-off checklist."}]'></div>

