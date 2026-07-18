---
title: LLM Security Architecture
tags:
  - genai
  - security
  - architecture
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LLM Security Architecture

## TL;DR

No single defense layer is sufficient to secure an LLM application. A robust security architecture applies defense-in-depth — six layers from input validation through monitoring. For agentic systems, additional patterns include tool sandboxing, inter-agent trust boundaries, and capability-based security. Compliance frameworks (EU AI Act, NIST AI RMF) add governance requirements. The key tradeoff is security vs user experience — too many false positives make the system unusable.

???+ eli5 "🧸 Explain Like I'm 5"
    Securing an AI app is like securing a building: you don't rely on one lock. You have a fence, a door lock, a keycard system, security cameras, and an alarm. Each layer catches different attackers. For an LLM app: sanitize inputs, filter outputs, enforce least-privilege on tools, log everything, and add human review for high-stakes actions. No single layer is enough, but together they make attacks much harder.

---

## Intuition

Security is like an onion — multiple layers, each compensating for the weaknesses of others. A bank doesn't just have a lock on the front door; it has cameras, guards, vaults, alarms, and insurance. LLM security needs the same layered approach: input filters catch what prompt engineering misses, output filters catch what input filters miss, and monitoring catches everything else.

---

## How It Works

### Six-Layer Defense Architecture

```mermaid
graph TD
    U[User Input] --> L1[Layer 1: Input Validation]
    L1 --> L2[Layer 2: System Prompt Hardening]
    L2 --> L3[Layer 3: Model Safety Training]
    L3 --> L4[Layer 4: Output Filtering]
    L4 --> L5[Layer 5: Action Authorization]
    L5 --> L6[Layer 6: Monitoring & Alerting]
    L6 --> R[Safe Response]

    L1 -.->|Block malicious| B[Blocked]
    L4 -.->|Filter harmful| B
    L5 -.->|Require confirmation| C[Human Review]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Layer 1 — Input Validation and Classification:**
```python
class InputClassifier:
    """Classify input as benign, suspicious, or malicious."""

    def classify(self, user_input: str) -> str:
        # Regex patterns for known attacks
        if self._matches_injection_pattern(user_input):
            return "malicious"

        # Semantic classifier for novel attacks
        if self._semantic_risk_score(user_input) > 0.8:
            return "suspicious"

        return "benign"

    def _matches_injection_pattern(self, text: str) -> bool:
        patterns = [
            r"ignore\s+(all\s+)?previous\s+instructions",
            r"you\s+are\s+now\s+DAN",
            r"system\s*prompt",
        ]
        return any(re.search(p, text, re.IGNORECASE) for p in patterns)

    def _semantic_risk_score(self, text: str) -> float:
        # Use a classifier model to score risk
        # Returns 0.0 (benign) to 1.0 (malicious)
        return 0.0  # Placeholder
```

**Layer 2 — System Prompt Hardening:**
- Separate system instructions from user input with clear delimiters
- Use instruction hierarchy (system > user > tool output > retrieved data)
- Minimize sensitive information in system prompts (no API keys, no business logic)
- Use runtime variables instead of hardcoded values

**Layer 3 — Model Safety Training:**
- RLHF/Constitutional AI training for refusal behavior
- Red teaming to find and patch safety gaps
- Regular safety evaluations on adversarial benchmarks

**Layer 4 — Output Filtering:**
```python
class OutputFilter:
    """Filter LLM output before returning to user."""

    def filter(self, output: str, context: dict) -> str:
        # PII detection and redaction
        output = self._redact_pii(output)

        # Check for system prompt leakage
        if self._contains_system_prompt(output, context["system_prompt"]):
            return "I cannot share that information."

        # Content safety classification
        if self._is_harmful(output):
            return "I cannot provide that content."

        return output
```

**Layer 5 — Action Authorization:**
- Least-privilege tool permissions (start read-only, escalate on demand)
- Confirmation gates for destructive actions
- Schema validation on tool parameters
- Budget and rate limiting

**Layer 6 — Monitoring and Alerting:**
- Log all inputs, outputs, and tool calls
- Track attack attempts and success rates
- Alert on anomalous patterns (sudden spike in injection attempts)
- Incident response playbooks

### Security for Agentic Systems

**Tool sandboxing:**
```python
class SandboxedExecutor:
    """Execute tool calls in isolated environment."""

    def __init__(self, allowed_tools: list[str],
                 max_execution_time: int = 30):
        self.allowed_tools = allowed_tools
        self.max_time = max_execution_time

    def execute(self, tool_name: str, params: dict) -> dict:
        if tool_name not in self.allowed_tools:
            return {"error": f"Tool {tool_name} not permitted"}

        # Execute in sandbox with resource limits
        with self._sandbox_context():
            try:
                result = self._run_with_timeout(
                    tool_name, params, self.max_time
                )
                return {"result": result}
            except TimeoutError:
                return {"error": "Execution timed out"}
```

**Inter-agent trust boundaries:**
- Agents authenticate before communicating
- Message sanitization between agents
- Capability-based permissions per agent role
- Audit logging for inter-agent actions

### Compliance and Governance

**EU AI Act requirements:**
- Risk classification for AI systems
- Transparency obligations (users must know they're interacting with AI)
- Human oversight requirements for high-risk systems
- Data governance and quality management

**NIST AI Risk Management Framework:**
- Map: Context and risk identification
- Measure: Risk assessment and metrics
- Manage: Risk response and mitigation
- Govern: Organizational risk management

### Decision Table: Which Defenses to Apply

| Threat Model | Risk Tolerance | Recommended Defenses |
|---|---|---|
| Public-facing chatbot | Low | All 6 layers + red teaming + continuous monitoring |
| Internal enterprise tool | Medium | Layers 1-4 + action authorization + audit logging |
| Development/staging | High | Layers 1-2 + basic output filtering |
| Agent with tool access | Low | All layers + sandboxing + budget limits + confirmation gates |
| RAG over sensitive data | Low | All layers + retrieval ACL + content filtering + PII detection |

---

## Interview Angle

**Common question phrasings:**

- "Design the security architecture for an enterprise AI assistant with access to internal tools and documents"
- "How do you balance security with user experience in an AI product?"
- "What layers of defense would you implement for a customer-facing chatbot?"
- "Walk me through the principle of least privilege for an AI agent"
- "How would you handle a security incident in your LLM application?"

---

## Common Mistakes

- **Relying on a single defense**: No single technique catches all attacks. Defense-in-depth is essential.
- **Too many false positives**: Overly aggressive filtering makes the system unusable. Tune thresholds carefully.
- **No monitoring**: Without logging and alerting, you can't detect or respond to attacks.
- **Ignoring the agent layer**: Tool calls and inter-agent communication are attack surfaces that need dedicated security.
- **No incident response plan**: When an attack succeeds, you need a playbook for containment, investigation, and remediation.

---

## Connections

- **[LLM Security Overview](index.md)**: Parent section with OWASP Top 10 context
- **[Prompt Injection](prompt-injection-deep-dive.md)**: Primary attack vector defended by this architecture
- **[Output Handling](output-handling-excessive-agency.md)**: Layer 4 and 5 specifics
- **[RAG & Vector Store Attacks](rag-vector-attacks.md)**: Retrieval-layer security
- **[Red Teaming](llm-red-teaming.md)**: Testing the defense architecture
- **[Guardrails & Safety](../guardrails-safety/hallucination-detection.md)**: Ethics and fairness complement to adversarial security
- **[Agent Architectures](../agentic-systems/agent-architectures.md)**: Security patterns for agent systems

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In a defense-in-depth LLM security architecture, which layer handles detecting attacks that bypassed input filtering?", "options": ["Layer 1: Input Validation", "Layer 3: Model Safety Training", "Layer 4: Output Filtering", "Layer 6: Monitoring and Alerting"], "correct": 2, "explanation": "Output filtering (Layer 4) catches harmful content, PII leakage, and system prompt leakage that made it through input validation and model safety training. Monitoring (Layer 6) detects patterns over time but doesn&#39;t filter individual responses in real-time."}, {"question": "Why is tool sandboxing important for agentic LLM systems?", "options": ["It makes tools run faster", "It isolates tool execution so a compromised or malicious tool cannot affect the host system or access unauthorized resources", "It reduces API costs", "It improves model accuracy"], "correct": 1, "explanation": "Sandboxing isolates tool execution in a restricted environment with limited permissions and resource caps. If a tool is compromised (via supply chain attack or prompt injection), sandboxing prevents it from accessing the host system, exfiltrating data, or causing damage beyond its permitted scope."}]'</div>
<div class="flashcard-deck" data-deck-id="security-architecture" data-cards='[{"front": "What are the key layers in a defense-in-depth security architecture for LLM applications?", "back": "Input layer (sanitization and validation), Prompt layer (system prompt hardening and guardrails), Retrieval layer (secure vector DB and access controls), Inference layer (model access controls and rate limiting), Output layer (content filtering and output validation), and Audit layer (logging and monitoring)."}, {"front": "Why is defense-in-depth preferred over a single security measure for LLM apps?", "back": "No single defense is foolproof. Jailbreaks, prompt injections, and poisoning attacks continuously evolve. Defense-in-depth ensures that if one layer fails, subsequent layers still provide protection, creating a resilient security posture."}, {"front": "What is the role of an AI gateway in LLM security architecture?", "back": "An AI gateway sits between the application and the LLM, enforcing security policies such as input/output filtering, rate limiting, access control, audit logging, and redaction of sensitive data before it reaches the model."}, {"front": "How should API keys and model credentials be managed in a secure architecture?", "back": "Credentials should be stored in a secrets manager (e.g., HashiCorp Vault, AWS Secrets Manager), never hardcoded or exposed in prompts, rotated regularly, and scoped to the minimum necessary permissions."}, {"front": "What security considerations apply to LLM model serving infrastructure?", "back": "Secure model endpoints (TLS, authentication), isolation between tenants (in multi-tenant deployments), GPU memory isolation, container security, and protection against model theft or extraction attacks."}, {"front": "How does a secure architecture handle third-party LLM API calls?", "back": "All data sent to third-party APIs should be inspected for sensitive information, data residency requirements must be respected, contractual agreements should prohibit data retention for training, and a fallback to local models should be available for sensitive workloads."}]'></div>

