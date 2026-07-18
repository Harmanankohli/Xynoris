---
title: "Tool Schema Design"
tags:
  - agentic-systems
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Tool Schema Design

## TL;DR

Tool schemas are the contract between an LLM and your system — they determine whether the model can correctly call your tools. A well-designed schema has clear, actionable descriptions, precisely typed parameters with sensible defaults, and thoughtful constraints that prevent invalid calls. The three most common failure modes are: vague descriptions (the model doesn't know when to use the tool), overly complex parameters (the model generates wrong arguments), and missing validation (the model passes invalid values that crash the runtime). Design schemas for the model, not for humans — write descriptions that help the model decide, keep parameter counts under 7, use enums instead of free-text strings, and always validate server-side.

**Interview key**: Tool schemas are the API design of agentic systems. Every schema decision affects how reliably the model uses the tool. Think of the model as a junior engineer — be explicit, provide guardrails, and handle errors gracefully.

???+ eli5 "🧸 Explain Like I'm 5"
    A tool schema is like an instruction sheet for a vending machine. If the instructions say "put in some money and press a button," you might put in the wrong amount or press the wrong button. Good instructions say "insert exactly $1.50 (quarters only), then press A3 for chips or B2 for candy." The better the instructions, the less likely you are to mess up. Tool schemas work the same way — they tell the LLM exactly what to do so it doesn't make mistakes.

---

## Intuition — The Vending Machine Analogy

A vending machine is a tool. Its interface is a tool schema.

**Bad vending machine:**
- Label: "Snacks"
- Buttons: A, B, C, D with no labels
- Payment: "Insert money"
- Result: You press A, get a random snack. You insert $5 for a $1.50 item — no change.

**Good vending machine:**
- Label: "Salty Snacks — chips, pretzels, nuts"
- Buttons: A1 (BBQ chips $1.50), A2 (Salt & vinegar $1.50), B1 (Pretzels $2.00)
- Payment: "Insert exact change or tap card. Quarters and $1 bills only."
- Result: You press A1, insert $1.50 in quarters, get BBQ chips.

The tool schema is the set of labels, buttons, and instructions on the vending machine. The LLM is the customer. If the schema is clear, the customer gets the right snack every time.

```mermaid
flowchart LR
    subgraph SchemaDesign["Schema Design Principles"]
        S1["Clear descriptions<br/>for model decision"]
        S2["Precise types<br/>with constraints"]
        S3["Sensible defaults<br/>for optional params"]
        S4["Validation gates<br/>server-side"]
    end

    SchemaDesign --> Tool["Tool Definition"]
    Tool --> LLM["LLM decides<br/>when and how to call"]
    LLM -->|"valid call"| Runtime["Runtime executes"]
    LLM -->|"invalid call"| Validate["Validation catches"]
    Validate --> Runtime

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### Anatomy of a Tool Schema

Every tool schema has three critical parts:

```json
{
  "name": "search_documents",
  "description": "Search internal documents by keyword. Returns matching document titles, summaries, and relevance scores.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "Search query — keywords or natural language phrase",
        "minLength": 2,
        "maxLength": 500
      },
      "max_results": {
        "type": "integer",
        "description": "Maximum number of results to return",
        "minimum": 1,
        "maximum": 50,
        "default": 10
      },
      "category": {
        "type": "string",
        "description": "Optional category filter",
        "enum": ["engineering", "design", "product", "marketing"],
        "default": null
      }
    },
    "required": ["query"]
  }
}
```

**The name** must be unique, descriptive, and use snake_case. Avoid abbreviations — `search_docs` is worse than `search_documents` because the model might not know what "docs" means.

**The description** is the most important field. The model uses it to decide whether to call this tool. Write it for the model, not for humans:

| Bad Description | Good Description |
|---|---|
| "Search documents" | "Search internal company documents by keyword. Use this when the user asks about policies, runbooks, or technical documentation." |
| "Get weather" | "Get current weather and forecast for a location. Includes temperature, humidity, wind speed, and precipitation probability." |
| "Process data" | "Run a data transformation pipeline on a CSV file. Supports filtering, aggregation, and column renaming." |

**The parameters** should be minimal — only what the model needs to specify. Use sensible defaults for everything else.

### Parameter Design Patterns

**Use enums instead of free-text strings:**

```json
// Bad — model might use any string
"severity": { "type": "string" }

// Good — model picks from options
"severity": {
  "type": "string",
  "enum": ["low", "medium", "high", "critical"],
  "description": "Severity level for the issue"
}
```

Enums constrain the model's output space, reducing hallucination. If the category is open-ended, provide examples instead:

```json
"category": {
  "type": "string",
  "description": "Category for the document. Examples: 'engineering', 'design', 'product', 'marketing'"
}
```

**Use ranges to constrain numbers:**

```json
// Bad
"max_results": { "type": "integer" }

// Good
"max_results": {
  "type": "integer",
  "minimum": 1,
  "maximum": 100,
  "default": 20,
  "description": "Maximum results to return (1-100)"
}
```

**Use oneOf/anyOf for variant parameters:**

```json
"filter": {
  "oneOf": [
    {
      "type": "object",
      "properties": {
        "field": { "type": "string", "enum": ["status"] },
        "value": { "type": "string", "enum": ["open", "closed"] }
      }
    },
    {
      "type": "object",
      "properties": {
        "field": { "type": "string", "enum": ["priority"] },
        "value": { "type": "integer", "minimum": 1, "maximum": 5 }
      }
    }
  ]
}
```

### Validation Strategy

Validation happens at three layers:

**Layer 1 — Schema Validation (automatic):** JSON Schema validation catches type mismatches, missing required fields, and enum violations. This is the first line of defense.

**Layer 2 — Semantic Validation (custom):** Business rules the schema can't express. "Start date must be before end date," "user must have permission to access this resource."

**Layer 3 — Safety Validation (security):** Injection detection, rate limit checks, authorization. "Does this user have access to this tool?"

```python
from typing import Any
import json


class ToolValidator:
    """Validates tool calls at all three layers."""

    def __init__(self):
        self._schemas: dict[str, dict] = {}

    def register_tool(self, name: str, schema: dict):
        self._schemas[name] = schema

    def validate(self, name: str, args: dict) -> list[str]:
        errors = []

        # Layer 1: Schema validation
        schema = self._schemas.get(name)
        if not schema:
            errors.append(f"Unknown tool: {name}")
            return errors

        input_schema = schema.get("inputSchema", {})
        properties = input_schema.get("properties", {})
        required = input_schema.get("required", [])

        # Check required fields
        for field in required:
            if field not in args:
                errors.append(f"Missing required field: {field}")

        # Check field types and constraints
        for field, value in args.items():
            if field not in properties:
                errors.append(f"Unknown field: {field}")
                continue

            spec = properties[field]
            errors.extend(
                self._validate_field(field, value, spec)
            )

        return errors

    def _validate_field(
        self, name: str, value: Any, spec: dict
    ) -> list[str]:
        errors = []
        expected = spec.get("type", "string")

        # Type check
        if not self._check_type(value, expected):
            errors.append(
                f"Field '{name}': expected {expected}, "
                f"got {type(value).__name__}"
            )
            return errors

        # String constraints
        if expected == "string":
            if "minLength" in spec and len(value) < spec["minLength"]:
                errors.append(
                    f"Field '{name}': min length {spec['minLength']}"
                )
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                errors.append(
                    f"Field '{name}': max length {spec['maxLength']}"
                )
            if "enum" in spec and value not in spec["enum"]:
                errors.append(
                    f"Field '{name}': must be one of {spec['enum']}"
                )

        # Number constraints
        if expected in ("integer", "number"):
            if "minimum" in spec and value < spec["minimum"]:
                errors.append(
                    f"Field '{name}': minimum is {spec['minimum']}"
                )
            if "maximum" in spec and value > spec["maximum"]:
                errors.append(
                    f"Field '{name}': maximum is {spec['maximum']}"
                )

        return errors

    def _check_type(self, value: Any, expected: str) -> bool:
        mapping = {
            "string": str, "number": (int, float),
            "integer": int, "boolean": bool,
            "array": list, "object": dict,
        }
        return isinstance(value, mapping.get(expected, str))
```

---

## Error Handling Patterns

### Consistent Error Responses

Every tool should return errors in a predictable format:

```json
{
  "status": "error",
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Invalid date range: start_date must be before end_date",
    "details": {
      "start_date": "2024-12-31",
      "end_date": "2024-01-01"
    }
  }
}
```

### Error Categories

| Category | Example | Model Recovery |
|---|---|---|
| **Validation error** | Missing field, type mismatch | Retry with corrected args |
| **Authorization error** | User lacks permission | Explain to user, don't retry |
| **Not found** | Resource doesn't exist | Ask user for different input |
| **Rate limit** | Too many requests | Wait and retry |
| **Internal error** | Server crash | Explain system issue |

### Structured Error Responses in Python

```python
from enum import Enum
from typing import Any


class ErrorCategory(str, Enum):
    VALIDATION = "VALIDATION_ERROR"
    AUTHORIZATION = "AUTHORIZATION_ERROR"
    NOT_FOUND = "NOT_FOUND"
    RATE_LIMIT = "RATE_LIMIT_EXCEEDED"
    INTERNAL = "INTERNAL_ERROR"


class ToolError(Exception):
    def __init__(
        self,
        category: ErrorCategory,
        message: str,
        details: dict[str, Any] | None = None,
        recoverable: bool = True,
    ):
        self.category = category
        self.message = message
        self.details = details or {}
        self.recoverable = recoverable

    def to_response(self) -> dict:
        return {
            "status": "error",
            "error": {
                "code": self.category.value,
                "message": self.message,
                "details": self.details,
            },
        }


class SafeToolResponse:
    """Wrapper that ensures consistent error handling."""

    @staticmethod
    def ok(data: Any) -> dict:
        return {"status": "ok", "data": data}

    @staticmethod
    def error(
        category: ErrorCategory | str,
        message: str,
        details: dict | None = None,
    ) -> dict:
        code = category.value if isinstance(
            category, ErrorCategory
        ) else category
        return {
            "status": "error",
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            },
        }
```

---

## Code Implementation

### Complete Tool Schema Design Example

```python
from typing import Any
from datetime import datetime


class TimeEntryTool:
    """Example tool with well-designed schema and error handling."""

    SCHEMA = {
        "name": "log_time_entry",
        "description": (
            "Log a time entry for project tracking. "
            "Use this when the user wants to record hours "
            "worked on a specific task or project."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "description": "Project name or ID",
                    "minLength": 2,
                    "maxLength": 100,
                },
                "task": {
                    "type": "string",
                    "description": "Task description",
                    "minLength": 5,
                    "maxLength": 500,
                },
                "hours": {
                    "type": "number",
                    "description": "Hours worked (0.25 to 24)",
                    "minimum": 0.25,
                    "maximum": 24,
                },
                "date": {
                    "type": "string",
                    "description": (
                        "Date of work in YYYY-MM-DD format. "
                        "Defaults to today."
                    ),
                    "pattern": "^\\d{4}-\\d{2}-\\d{2}$",
                },
            },
            "required": ["project", "task", "hours"],
        },
    }

    def execute(self, args: dict[str, Any]) -> dict:
        # Semantic validation
        if args.get("project") == "internal":
            raise ToolError(
                ErrorCategory.AUTHORIZATION,
                "Cannot log time to internal projects",
                recoverable=False,
            )

        # Parse date with default
        date_str = args.get("date") or datetime.now().strftime(
            "%Y-%m-%d"
        )
        date = datetime.strptime(date_str, "%Y-%m-%d")

        if date > datetime.now():
            raise ToolError(
                ErrorCategory.VALIDATION,
                "Cannot log time for future dates",
                details={"date": date_str},
            )

        # Execute
        entry = {
            "project": args["project"],
            "task": args["task"],
            "hours": args["hours"],
            "date": date_str,
        }
        # Save to database...
        return SafeToolResponse.ok(
            {"entry_id": "entry_123", "saved": entry}
        )
```

### Dynamic Tool Selection

When you have 50+ tools, the schema overhead consumes too many context tokens. Use dynamic tool selection:

```python
class ToolSelector:
    """Selects relevant tools based on query intent."""

    def __init__(self):
        self._tools: dict[str, dict] = {}

    def register(self, name: str, schema: dict, keywords: list[str]):
        self._tools[name] = {"schema": schema, "keywords": keywords}

    def select(
        self, query: str, max_tools: int = 10
    ) -> list[dict]:
        query_lower = query.lower()
        scored = []

        for name, info in self._tools.items():
            score = sum(
                2 if kw in query_lower else 0
                for kw in info["keywords"]
            )
            if score > 0:
                scored.append((score, info["schema"]))

        scored.sort(reverse=True)
        return [s for _, s in scored[:max_tools]]


selector = ToolSelector()
selector.register(
    "search_documents",
    {"name": "search_documents", "description": "..."},
    keywords=["search", "find", "document", "doc", "policy"],
)
selector.register(
    "get_weather",
    {"name": "get_weather", "description": "..."},
    keywords=["weather", "temperature", "forecast", "rain"],
)

query = "What's the weather like in Tokyo?"
selected = selector.select(query)
print(f"Selected {len(selected)} tools from registry")
```

---

## Interview Angle

**Q1: What makes a tool description good for an LLM vs. good for a human?**

A: Human descriptions explain what the tool does conceptually ("Search across company documents"). LLM descriptions must help the model decide when to call the tool, with decision triggers ("Use this when the user asks about policies, runbooks, or technical documentation"). Include usage examples and edge cases the model should handle. Test your descriptions: if the model calls the wrong tool, the description isn't specific enough.

**Q2: How many parameters should a tool have, and why?**

A: Ideally 3-5, hard maximum of 7. More parameters increase the chance the model generates invalid arguments. If you need more, split the tool into multiple simpler tools or use nested objects (oneOf/anyOf). Each additional parameter is another chance for the model to hallucinate or omit the wrong value.

**Q3: When should you use enums versus strings for parameters?**

A: Use enums when the set of valid values is known and finite (status codes, categories, severities). Use free-text strings when the value is truly open-ended (search queries, descriptions). Enums reduce hallucination by constraining the model's output space. For large enums (50+ values), consider an autocomplete helper tool instead.

**Q4: How do you handle the model passing invalid parameters?**

A: Three-layer validation. Layer 1 (schema): JSON Schema validates types, required fields, enums. Layer 2 (semantic): business rules like "start < end." Layer 3 (safety): injection detection, authorization. Return structured errors so the model can correct itself. Never trust LLM-generated input — always validate server-side.

**Q5: What's the trade-off between many small tools and few large tools?**

A: Many small tools are easier for the model to learn individually (each has a focused purpose), but the schema overhead consumes context tokens. Few large tools use fewer tokens but are harder for the model to call correctly (more parameters, more decision surface). Rule of thumb: 5-10 tools per agent, 3-5 parameters per tool. Use dynamic tool selection when you need more.

**Q6: How do you version tool schemas?**

A: Add version metadata to the tool definition. When schemas change, run both versions in parallel during migration. Use deprecation notices in descriptions ("Use create_document_v2 instead — this will be removed"). Monitor which version the model calls and migrate when the old version sees zero usage.

**Q7: What role does the tool name play in model decision-making?**

A: The name is the first thing the model sees. Use descriptive verb_noun patterns: `search_documents`, `send_email`, `create_ticket`. Avoid generic names (`process`, `handle`, `run`) and abbreviations (`get_doc` vs. `get_document`). The name should make the tool's purpose obvious without reading the description.

---

## Common Mistakes

- **Vague descriptions that don't help the model decide**: "Processes data" tells the model nothing. "Transforms CSV files by applying filtering, aggregation, and column renaming operations" tells the model exactly when to use it.
- **No server-side validation**: Relying solely on the model to produce valid arguments. The model can and will generate invalid values — validate every argument server-side.
- **Too many parameters**: 10+ parameters guarantee the model will get some wrong. Split into smaller tools or use nested objects.
- **Inconsistent error formats**: Some tools return `{"error": "msg"}`, others return `{"status": 500, "message": "msg"}`. The model can't learn error recovery if every tool speaks a different error language.
- **No default values**: Every parameter required means every call needs perfect argument generation. Use defaults for anything the model can infer or omit.
- **Descriptions that describe types instead of purpose**: "A string parameter" tells the model nothing. "The search query — a natural language phrase describing what the user is looking for" helps the model choose the right value.
- **Ignoring the context token cost of tool schemas**: Each tool schema costs 200-500 tokens. With 30 tools, that's 6K-15K tokens consumed before the conversation starts. Use dynamic selection at scale.

---

## Connections

- **[Tool Use & Function Calling](tool-use.md)**: The primer on tool use. Tool schema design is the implementation detail that makes or breaks tool use in production.
- **[MCP Deep Dive](mcp-deep-dive.md)**: MCP tools use the same JSON Schema format. Understanding schema design helps you build better MCP servers.
- **[Structured Output](../production-patterns/structured-output.md)**: Structured outputs (constrained decoding) use similar schema patterns. The same design principles apply to output schemas.
- **[Agent Architectures](agent-architectures.md)**: Tool schema design differs by agent architecture — ReAct agents need different schemas than plan-and-execute agents.
- **[Agent Safety & Guardrails](agent-safety-guardrails.md)**: Schema validation is a safety mechanism. It prevents the model from calling tools with invalid or dangerous arguments.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most important field in a tool schema for helping the LLM decide when to call the tool?", "options": ["The parameter types", "The tool name", "The tool description — it helps the model understand the tool&#39;s purpose and when to use it", "The default values"], "correct": 2, "explanation": "The description is the most important field because the model uses it to decide whether to call this tool. A good description tells the model both what the tool does and, crucially, when to use it. Include decision triggers like &#39;Use this when the user asks about...&#39;."}, {"question": "What is the recommended maximum number of parameters for a single tool?", "options": ["3-5 parameters (hard maximum of 7)", "10-15 parameters", "No limit — parameters don&#39;t affect model performance", "Exactly 1 parameter"], "correct": 0, "explanation": "Each additional parameter increases the chance the model generates invalid arguments or omits required values. Keep tools focused with 3-5 parameters maximum. If you need more, split into multiple simpler tools or use nested oneOf/anyOf objects."}, {"question": "When should you use enums for a parameter?", "options": ["Always — enums are always better than strings", "When the set of valid values is known and finite (status codes, categories, severity levels)", "When you want to reduce token usage", "Never — enums confuse the LLM"], "correct": 1, "explanation": "Use enums when valid values are known and finite. Enums constrain the model&#39;s output space, reducing the chance of hallucinated values. For truly open-ended values like search queries or descriptions, use free-text strings with length constraints."}, {"question": "What are the three layers of tool call validation?", "options": ["Network, disk, memory", "Schema validation, semantic validation, safety validation", "Input, process, output", "Pre-execution, execution, post-execution"], "correct": 1, "explanation": "Layer 1 (schema validation): JSON Schema enforces types, required fields, and enum values. Layer 2 (semantic validation): business rules like &#39;start date before end date.&#39; Layer 3 (safety validation): injection detection, authorization, and rate limit checks. All three layers must pass before execution."}, {"question": "Why should tool schemas include default values?", "options": ["Default values are not necessary — the model should specify everything", "Defaults reduce the number of parameters the model must generate correctly, improving reliability", "Defaults make the schema easier to read for humans", "Defaults are required by the JSON Schema specification"], "correct": 1, "explanation": "Default values reduce the number of parameters the model must generate correctly. If a model omits an optional parameter with no default, the call fails. With a sensible default, the call succeeds. This is especially important for parameters the model can infer from context (e.g., defaulting to today&#39;s date for a time entry)."}]'></div>
