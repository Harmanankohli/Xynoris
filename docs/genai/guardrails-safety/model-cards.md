---
title: "Model Cards"
tags:
  - guardrails-safety
  - governance
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Model Cards

Model cards, dataset cards, and system cards as documentation standards for responsible AI model releases and transparency.

## TL;DR

Model cards are structured documentation sheets for ML models that disclose intended use, evaluation results, limitations, and fairness considerations — analogous to nutrition labels for food. The framework includes three card types: model cards (for trained models), dataset cards (for training/evaluation datasets), and system cards (for deployed AI systems). The goal is to bridge the gap between model developers and downstream users by standardizing what information is disclosed. The most widely adopted format is from Mitchell et al. (2019), now formalized in Hugging Face's model hub and required by major AI labs for significant releases.

## Intuition

```mermaid
graph LR
    subgraph "Transparency Stack"
        A[Model Card]
        B[Dataset Card]
        C[System Card]
    end
    
    subgraph "What They Document"
        D[Intended Use]
        E[Evaluation Results]
        F[Limitations]
        G[Fairness]
        H[Safety]
    end
    
    A --> D
    A --> E
    A --> F
    B --> D
    B --> E
    C --> G
    C --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

Model cards are like the nutrition facts panel on food packaging. You wouldn't eat something without knowing its ingredients, calories, and allergens. Similarly, you shouldn't use an ML model without knowing its training data, performance characteristics, and known failure modes.

The problem model cards solve: ML models are released without standardized documentation. A developer downloads a model and has no idea what it was trained on, how it performs across different demographics, or what its failure modes are.

## How It Works

### Model Cards

The model card format (Mitchell et al., 2019) specifies these sections:

| Section | Content | Example |
|---|---|---|
| Model Details | Developer, version, architecture, training data | "GPT-4, OpenAI, Transformer" |
| Intended Use | Primary use cases, out-of-scope uses | "Chatbot, not medical advice" |
| Factors | Demographic groups, environmental conditions | "Performance by language, region" |
| Metrics | Evaluation measures, thresholds | "Accuracy, F1, bias metrics" |
| Evaluation Data | Datasets, preprocessing, sample sizes | "MMLU, HumanEval, 5000 samples" |
| Training Data | Source, size, preprocessing, license | "Common Crawl, 45TB" |
| Quantitative Analyses | Performance breakdown by group | "Accuracy: 90% overall, 82% on dialect X" |
| Ethical Considerations | Fairness, privacy, sensitive use | "Potential for biased outputs" |
| Caveats & Recommendations | Known limitations, deployment advice | "Not suitable for high-stakes decisions" |

### Dataset Cards

Dataset cards extend the model card concept to the data layer, documenting:

- **Motivation:** Why was the dataset created?
- **Composition:** What instances does it contain?
- **Collection process:** How was data acquired?
- **Preprocessing:** How was data cleaned/labeled?
- **Uses:** What tasks is it suitable for?
- **Distribution:** How is it shared and accessed?
- **Maintenance:** Who maintains it and how?

### System Cards

System cards document the full deployed system, not just the model:

```python
@dataclass
class SystemCard:
    """Documentation structure for an AI system."""
    
    # System identity
    system_name: str
    version: str
    developer: str
    release_date: str
    
    # Components
    base_model: str
    safety_modules: list
    monitoring_infrastructure: str
    
    # Evaluation
    capability_scores: dict
    safety_evaluation_results: dict
    red_teaming_summary: str
    
    # Risk assessment
    intended_use_cases: list
    out_of_scope_use_cases: list
    known_limitations: list
    failure_modes: list
    
    # Governance
    review_process: str
    approval_status: str
    responsible_team: str
    escalation_procedures: str
```

## The Model Card Evaluation Framework

The model card also serves as an evaluation framework — it forces developers to answer hard questions before release:

```mermaid
graph TD
    A[Pre-Release] --> B[Create Model Card Draft]
    B --> C[Run Evaluation Suite]
    C --> D{Fill Quantitative Section}
    D --> E[Assess Ethical Considerations]
    E --> F{Review Limitations}
    F --> G[Publish Model Card]
    G --> H[Post-Release Updates]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Model Card Generator

```python
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime

@dataclass
class ModelCard:
    """Generate structured model card documentation."""
    
    # Required fields
    model_name: str
    model_version: str
    developer: str
    model_architecture: str
    release_date: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # Intended use
    intended_use: str = ""
    out_of_scope_uses: List[str] = field(default_factory=list)
    
    # Factors and metrics
    relevant_factors: List[str] = field(default_factory=list)
    evaluation_metrics: List[str] = field(default_factory=list)
    
    # Evaluation data
    evaluation_datasets: List[str] = field(default_factory=list)
    evaluation_results: Dict[str, float] = field(default_factory=dict)
    
    # Training data
    training_data_source: str = ""
    training_data_size: str = ""
    training_data_license: str = ""
    
    # Fairness evaluation
    fairness_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Limitations
    known_limitations: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    def generate_markdown(self) -> str:
        """Generate model card in markdown format."""
        sections = []
        
        # Header
        sections.append(f"# Model Card: {self.model_name} v{self.model_version}")
        sections.append(f"\n**Developer:** {self.developer}")
        sections.append(f"**Release Date:** {self.release_date}")
        sections.append(f"**Architecture:** {self.model_architecture}\n")
        
        # Intended Use
        sections.append("## Intended Use")
        sections.append(self.intended_use or "No specified.")
        if self.out_of_scope_uses:
            sections.append("\n**Out-of-scope use cases:**")
            for use in self.out_of_scope_uses:
                sections.append(f"- {use}")
        
        # Factors and Metrics
        sections.append("\n## Factors and Metrics")
        sections.append(f"**Relevant factors:** {', '.join(self.relevant_factors)}")
        sections.append(f"**Evaluation metrics:** {', '.join(self.evaluation_metrics)}")
        
        # Evaluation Results
        sections.append("\n## Evaluation Results")
        if self.evaluation_results:
            for metric, score in self.evaluation_results.items():
                sections.append(f"- {metric}: {score:.3f}")
        
        # Fairness
        sections.append("\n## Fairness Evaluation")
        if self.fairness_metrics:
            for group, metrics in self.fairness_metrics.items():
                sections.append(f"\n### {group}")
                for metric, value in metrics.items():
                    sections.append(f"- {metric}: {value:.3f}")
        
        # Limitations
        sections.append("\n## Known Limitations")
        if self.known_limitations:
            for limitation in self.known_limitations:
                sections.append(f"- {limitation}")
        
        # Recommendations
        sections.append("\n## Recommendations")
        if self.recommendations:
            for rec in self.recommendations:
                sections.append(f"- {rec}")
        
        return "\n".join(sections)

# Example usage
model_card = ModelCard(
    model_name="Xynoris-Safe-7B",
    model_version="1.0.0",
    developer="Xynoris AI",
    model_architecture="Transformer Decoder, 7B parameters",
    intended_use="General-purpose text generation with safety guardrails",
    out_of_scope_uses=["Medical diagnosis", "Legal advice", "Weapons development"],
    relevant_factors=["Language", "Region", "Dialect"],
    evaluation_metrics=["MMLU", "HellaSwag", "Safety Bench"],
    evaluation_results={"MMLU": 0.72, "HellaSwag": 0.81, "Safety Bench": 0.94},
    evaluation_datasets=["MMLU", "HellaSwag", "Xynoris-Safety-v1"],
    training_data_source="Filtered web corpus + curated datasets",
    training_data_size="3.5TB",
    training_data_license="Mixed (permissive licenses only)",
    fairness_metrics={
        "English": {"Accuracy": 0.85, "Refusal Rate": 0.03},
        "Dialect_A": {"Accuracy": 0.72, "Refusal Rate": 0.07},
    },
    known_limitations=[
        "May exhibit reduced performance on low-resource languages",
        "Safety guardrails can be bypassed with adversarial inputs",
        "Not benchmarked for non-English tasks"
    ],
    recommendations=[
        "Deploy with content filtering layer",
        "Monitor for distribution shift",
        "Regularly update safety evaluations"
    ]
)

print(model_card.generate_markdown())
```

### Dataset Card Generator

```python
@dataclass
class DatasetCard:
    """Generate structured dataset card documentation."""
    
    dataset_name: str
    dataset_version: str
    developer: str
    
    # Composition
    num_instances: int
    languages: List[str]
    annotation_types: List[str]
    
    # Collection
    collection_method: str
    collection_period: str
    data_sources: List[str]
    
    # Preprocessing
    preprocessing_steps: List[str]
    license_info: str
    
    # Ethical considerations
    potential_biases: List[str]
    privacy_measures: List[str]
    
    def generate_markdown(self) -> str:
        sections = [
            f"# Dataset Card: {self.dataset_name}",
            f"\n**Developer:** {self.developer}",
            f"**Version:** {self.dataset_version}",
            f"**Size:** {self.num_instances:,} instances",
            
            "\n## Composition",
            f"**Languages:** {', '.join(self.languages)}",
            f"**Annotation types:** {', '.join(self.annotation_types)}",
            
            "\n## Collection",
            f"**Method:** {self.collection_method}",
            f"**Period:** {self.collection_period}",
           
            "\n## Ethical Considerations",
        ]
        
        if self.potential_biases:
            sections.append("**Known biases:**")
            for bias in self.potential_biases:
                sections.append(f"- {bias}")
        
        return "\n".join(sections)
```

## Interview Angle

**What interviewers want to hear:**

- **The standardization value:** Model cards create a common language for model documentation, making it easier for downstream users to make informed decisions.
- **The transparency-accountability link:** Model cards are a transparency mechanism but become accountability tools when regulators or users hold developers to the claims in the card.
- **The limitation of self-reporting:** Model cards are written by the developer. There's no third-party verification for most claims. Trust depends on the developer's reputation.

**Common question phrasings:**

- "What are the essential sections of a model card?"
- "How do model cards improve AI safety?"
- "What's the difference between a model card and a system card?"
- "What are the limitations of model cards as a transparency mechanism?"
- "Design a model card for a large language model."
- "How would you verify the claims made in a model card?"
- "What factors should be included in a fairness evaluation section?"
- "How do model cards relate to regulatory compliance?"

## Common Mistakes & Misconceptions

- **Treating model cards as documentation checkboxes:** A model card isn't just a form to fill — it's a governance tool that forces developers to evaluate their model systematically.
- **Confusing model cards with marketing materials:** Model cards should disclose limitations and failures, not just impressive results. A card without caveats is suspicious.
- **Assuming model cards are static:** Model cards should be updated as new evaluations are conducted and new limitations discovered.
- **Neglecting the out-of-scope section:** The out-of-scope uses section is often the most important — it tells users what not to do with the model.
- **Using model cards as a substitute for actual safety work:** A well-written card doesn't make a model safe. It documents safety characteristics.

## Connections

- **[Data Provenance](data-provenance.md)**: Model cards reference dataset cards and training data provenance. The two documentation standards work together.
- **[Fairness Criteria](fairness-criteria.md)**: The fairness evaluation section of model cards uses the mathematical fairness definitions documented in that page.
- **[Regulation & Compliance](regulation-compliance.md)**: Model cards support regulatory compliance by providing the documentation that auditors look for.
- **[Copyright & Data Governance](copyright-data-governance.md)**: The training data license and provenance sections of model cards connect to data governance.
- **[Red Teaming](../security/llm-red-teaming.md)**: Red teaming results are a key input to the safety evaluation section of system cards.

## References

- Mitchell, M. et al. (2019). "Model Cards for Model Reporting." ACM Conference on Fairness, Accountability, and Transparency. arXiv:1810.03993.
- Gebru, T. et al. (2021). "Datasheets for Datasets." Communications of the ACM. arXiv:1803.09010.
- Hugging Face. (2022). "Model Card Guide." huggingface.co/docs.
- OpenAI. (2023). "GPT-4 System Card." openai.com.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary purpose of a model card?", "options": ["To provide standardized documentation of a model&#39;s intended use, evaluation results, limitations, and fairness considerations", "To advertise the model&#39;s capabilities to potential customers", "To serve as a legal contract between the developer and user", "To replace the need for model evaluation entirely"], "correct": 0, "explanation": "Model cards provide structured, standardized documentation about a model&#39;s intended use, evaluation results, limitations, and ethical considerations — analogous to nutrition labels for food."}, {"question": "What distinguishes a system card from a model card?", "options": ["A system card documents the full deployed system including safety modules and monitoring, not just the model", "A system card is only for proprietary models", "There is no meaningful difference between the two", "A system card is only required for open-source models"], "correct": 0, "explanation": "System cards document the entire deployed system — base model, safety modules, monitoring infrastructure, evaluation results, and risk assessment. Model cards focus on the model itself."}, {"question": "Why is the out-of-scope use section particularly important in a model card?", "options": ["It tells users what not to do with the model, preventing misuse in inappropriate or dangerous applications", "It lists the model&#39;s best-performing applications", "It serves as marketing copy for the model", "It is required by law in most jurisdictions"], "correct": 0, "explanation": "The out-of-scope uses section tells users what the model is not designed for, preventing deployment in inappropriate or dangerous contexts like medical diagnosis or legal advice."}, {"question": "What is a key limitation of model cards as a governance tool?", "options": ["Model cards are self-reported by the developer with no third-party verification for most claims", "Model cards cannot include quantitative results", "Model cards are too expensive to produce", "Model cards are currently illegal in some jurisdictions"], "correct": 0, "explanation": "Model cards rely on self-reporting by developers. There is typically no independent verification of the claims. Trust in the card depends on the developer&#39;s reputation and accountability."}, {"question": "What information should the training data section of a model card include?", "options": ["Data source, size, preprocessing steps, and license information", "Only the total size of the dataset", "The names of all data annotators", "The exact content of the training data"], "correct": 0, "explanation": "The training data section should document the data source, size, preprocessing steps, and license — giving users enough information to assess data quality and potential biases."}]'></div>
