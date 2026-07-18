---
title: Domain-Specific RAG
tags:
  - genai
  - rag
  - domain-specific-rag
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Domain-Specific RAG

## TL;DR

Off-the-shelf RAG with generic embeddings and naive chunking works great for Wikipedia but fails on specialized corpora. Domain-specific tuning — custom embeddings, structure-aware chunking, metadata filtering, domain-tuned prompts, and retrieval-aware fine-tuning — separates a demo from a production legal, medical, financial, or code RAG system. Each vertical has a different set of levers that matter most. You don't need all of them; you need the right ones for your domain.

## Intuition

General-purpose RAG is a generalist doctor. They'll handle a routine checkup fine, but ask them to interpret a cardiology-specific MRI or a complex legal deposition — they miss the subtleties. Domain-specific RAG is the specialist: they know the terminology, understand the document structure, recognize what's relevant and what's dangerous. Same underlying pipeline, but every component is tuned to the vertical.

!!! tip "Analogy"
    Think of domain-specific RAG like a custom-tailored suit vs. off-the-rack. The off-the-rack fits most people okay. The tailored suit fits *your* measurements — the shoulder slope, the sleeve length, the fabric weight. Domain tuning does the same for your RAG pipeline: embedding, chunking, filtering, prompting — all cut to your corpus.

## Why Domain-Specific Tuning Matters

Three problems kill general-purpose RAG on specialized corpora:

**Vocabulary mismatch.** Off-the-shelf embeddings (text-embedding-3-small, BAAI/bge-base) are trained on web text. They don't know that "MI" in a medical note means "myocardial infarction," not "Michigan." A query for "heart attack treatment guidelines" might retrieve a document about "MI management" only if the embedding model has seen that association. PubMedBERT was trained on 20M biomedical abstracts — it knows.

**Structure destruction.** Naive chunking splits at arbitrary token boundaries. It doesn't know that a legal statute's section 3.1(b) is a self-contained unit, or that a 10-K's "Revenue Recognition" policy should stay together. Chunk by structure, not by token count, and your retrieval quality jumps.

**Context contamination.** Generic RAG can't filter by jurisdiction, date, evidence grade, or document type. A medical RAG without evidence grading might retrieve a 1990 case study when the user asked for recent RCTs. Metadata filtering is a hard requirement, not a nice-to-have.

## Vertical-Specific Patterns

### Legal RAG

Legal documents are the most structured text humans produce — and the most citation-dependent. A legal RAG system must:

- **Preserve hierarchy.** Statute → Title → Section → Subsection → Clause. Each level is a referenceable unit. Chunk by these boundaries, not by token windows.
- **Link citations.** "As established in *Smith v. Jones*, 456 U.S. 123 (1985)" — the system should resolve that citation, retrieve the referenced case, and surface it alongside the answer.
- **Handle temporal versioning.** Statutes change. "What does Section 5 of the Securities Act say?" — in what year? RAG must support date-filtered retrieval.
- **Support jurisdictional filtering.** Federal vs. state, district vs. circuit. A California employment lawyer doesn't want New York cases.
- **Quote precisely.** Legal answers require exact quotes with paragraph and line references. The system must return source location, not just a paraphrased summary.

The hardest part? Citation chaining. One case cites another, which cites another. Multi-hop RAG (see [Advanced RAG](advanced-rag.md)) with citation-aware retrieval is often the right approach.

### Medical RAG

Medical RAG has the highest stakes — a wrong answer can cause real harm. Critical requirements:

- **Terminology normalization.** SNOMED CT, ICD-10/11, RxNorm, LOINC. Map free-text queries to standard codes before retrieval. Query "What treats hypertension?" should normalize to SNOMED CT concept 38341003 (Essential hypertension) and retrieve documents tagged with that code.
- **Evidence grading.** Not all sources are equal. RCTs > systematic reviews > cohort studies > case reports > expert opinion. Filter or rank by evidence level. A clinician needs to know: "Is this recommendation from a meta-analysis or a single case study?"
- **Patient safety guardrails.** Never retrieve or surface information contradicted by the patient's known allergies, drug interactions, or comorbidities. This requires structured patient data alongside the RAG pipeline — see [Agentic RAG](agentic-rag.md) for patterns.
- **Drug interaction awareness.** If the query is about drug A, the system should proactively surface drug-drug interactions with drugs B, C, and D — even if the user didn't ask.

Medical RAG is not a retrieval problem. It's a safety problem that involves retrieval.

### Financial RAG

Financial RAG is a precision game. A decimal point error in a revenue number is a regulatory violation.

- **Tabular data extraction.** 10-Ks and earnings calls contain dense tables. Standard chunking destroys table structure. Use table-aware chunking (detect table boundaries, preserve row/column headers) or multimodal RAG that processes the PDF page directly.
- **Temporal queries.** "What was Google's Q3 2024 revenue?" requires date-aware retrieval — find the Q3 2024 filing, not Q2 2024 or the 2023 annual report. Metadata filtering on filing period is essential.
- **Numerical precision.** When the model outputs "revenue was ~$80 billion," that's not good enough for finance. The answer should be "$80.79 billion, per the Q3 2024 10-Q filed October 24, 2024." Set the system prompt to demand exact numbers and source citations.
- **Regulatory disclaimers.** Every answer needs appropriate disclaimers. "This is not financial advice." "Past performance does not guarantee future results." The prompt should enforce this.
- **Real-time data integration.** Stock prices, FX rates, market data change by the second. For real-time queries, CAG (see [Cache-Augmented Generation](cache-augmented-generation.md)) won't work — you need RAG with up-to-the-second retrieval.

### Code RAG

Code RAG serves developers asking questions about codebases. The structure of code is fundamentally different from prose.

- **AST-aware chunking.** Chunk by function, class, or method — not by token window. A function is a self-contained semantic unit. Breaking a 200-line function across two chunks loses the context the LLM needs to understand it.
- **Language-specific embeddings.** CodeBERT, CodeBERTa, or StarCoder embeddings capture code semantics better than text embeddings. `def add(a, b): return a + b` and `def sum(x, y): return x + y` are semantically identical — a text embedding might miss that.
- **Dependency resolution.** A function calls another function 3 files away. The RAG system should retrieve not just the function in question but its dependencies. This is essentially multi-hop RAG over a call graph.
- **Repository-level context.** A single chunk of code often doesn't carry enough context. The system should retrieve the file header, imports, and the enclosing module. Repository-level RAG (repo-level indexing, not file-level) is an active research area.
- **API documentation structure.** Retrieve docs + usage examples together. "How do I use pandas.DataFrame.groupby?" should return the docstring, the method signature, and a usage example — ideally from the same chunk.

## Tuning Levers

### Embedding Model

You have three options, in increasing order of effectiveness:

1. **Off-the-shelf domain model.** Use an existing domain-specific embedding: PubMedBERT (medical), Legal-BERT (legal), FinBERT (financial), CodeBERT (code). Better than general embeddings, zero training cost.
2. **Fine-tune on domain corpus.** Take a general embedding model and fine-tune on your documents using contrastive learning. Tools like `sentence-transformers` make this straightforward with a few hundred labeled query-document pairs.
3. **Fine-tune with labeled relevance judgments.** If you have expert-annotated relevance pairs (query, relevant_doc, irrelevant_doc), fine-tune with triplet loss. This is the gold standard.

```mermaid
graph LR
    A[General Embedding Model] --> B{Sufficient?}
    B -->|Yes| C[Use As-Is]
    B -->|No| D{Has domain model?}
    D -->|Yes| E[Use Domain Model]
    D -->|No| F[Fine-tune on Domain Corpus]
    F --> G[Optional: Fine-tune with Relevance Judgments]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Chunking Strategy

Domain-aware chunking is non-negotiable:

| Domain | Chunk Boundary | Unit Size |
|--------|---------------|-----------|
| Legal | Statute → Section → Subsection | 200-500 words per section |
| Medical | Clinical note section (History, Assessment, Plan) | 150-400 words per section |
| Financial | 10-K item, table boundary | 200-600 words per item |
| Code | Function, class, method | One unit per chunk |

See [Chunking Strategies](chunking-strategies.md) for implementation patterns.

### Metadata Filtering

Every chunk should carry metadata. Without metadata, your RAG system is blind:

- **Legal:** Jurisdiction, court, date enacted, date repealed, citation, statute number
- **Medical:** ICD code, SNOMED CT ID, study type, publication date, evidence grade, patient demographics
- **Financial:** Ticker, filing date, filing type (10-K, 10-Q, 8-K), fiscal period, GAAP/non-GAAP
- **Code:** Language, file path, function name, class name, dependency version, module name

Store this in the vector DB metadata field. Filter at query time. Most vector databases support structured metadata filtering alongside vector search.

### Prompt Engineering

Domain-specific system prompts are your cheapest tuning lever:

```text
Legal system prompt: "Cite every claim with the exact statute or case reference.
Use Bluebook citation format. If you are not certain, say so — do not fabricate
citations. This is not legal advice."

Medical system prompt: "Always state the evidence grade for each recommendation
(RCT, meta-analysis, cohort study, case report, expert opinion). Flag drug
interactions. Include relevant ICD and SNOMED codes."
```

### RAFT — Retrieval-Augmented Fine-Tuning

RAFT (Retrieval-Augmented Fine-Tuning, from the 2024 paper by Zhang et al.) fine-tunes the LLM itself to better handle retrieved context. Here's the idea:

Instead of training the LLM on (query, answer) pairs, train it on (query, documents_set, answer) triples where the document set contains one "oracle" document (the one that contains the answer) and several "distractor" documents (related but answer-irrelevant). The model learns to attend to the right document and ignore the noise.

Formally, for each training example, construct:

$$D_{\text{train}} = \{d_{\text{oracle}}\} \cup \{d^{(1)}_{\text{distractor}}, \dots, d^{(k)}_{\text{distractor}}\}$$

<!-- eli5-skip: explained in prose above -->

The model is fine-tuned to maximize $p(a \mid q, D_{\text{train}})$ — the probability of the correct answer given the question and document set.

???+ eli5 "🧸 Explain Like I'm 5"
    RAFT: learning to find needles in haystacks. Training example: Query q = "What was Q3 revenue?" Oracle doc d_oracle = "Q3 2023 revenue: $45M (up 12%)." Distractor 1: d₁ = "Q2 revenue was $40M." (wrong quarter). Distractor 2: d₂ = "Q3 expenses: $30M." (wrong metric). Distractor 3: d₃ = "In Q3 we launched 3 products." (related but irrelevant). Training set D_train = {d_oracle, d₁, d₂, d₃}. Model input: q + D_train (4 docs, 400 tokens). Target: a = "$45M". Loss: -log p(a | q, D_train). After 10K such examples (1 oracle + 3-5 distractors each), model learns attention pattern: high weight on oracle doc, low on distractors. Deployment: retriever returns 10 docs (2 relevant, 8 noise). RAFT-tuned model ignores the 8, focuses on the 2 → robust to retrieval errors. Compared to vanilla fine-tuning (oracle only, no distractors): +18% F1 on legal QA when retriever@10 has 70% precision (7 wrong docs per query).

**Trade-offs:**
- **Pros:** Significant retrieval robustness gains, especially when retrieval quality is noisy. The model learns to be skeptical of irrelevant context.
- **Cons:** Requires fine-tuning infrastructure (GPU hours, training pipeline). The domain must be relatively stable — you re-fine-tune when the corpus or task changes significantly.

Try RAFT when you have a bounded, stable domain and the budget for fine-tuning. For fast-changing domains or small teams, prompt engineering + embedding fine-tuning gives 80% of the benefit at 10% of the cost.

### Evaluation

Generic RAG evaluation (e.g., NDCG@10 on MS MARCO) won't tell you if your legal RAG system cites the right jurisdiction. You need domain-specific eval:

- **Legal:** Expert-annotated relevance by jurisdiction, citation accuracy, temporal accuracy (does the answer use the current version of the statute?)
- **Medical:** Clinical QA datasets (MedQA, MedMCQA), evidence grade adherence, safety violation rate
- **Financial:** Numerical precision (tolerance: < 0.1% error), temporal accuracy, regulatory compliance
- **Code:** Code retrieval benchmarks (CodeSearchNet, CoSQA), dependency resolution accuracy

See [RAG Evaluation](rag-evaluation.md) for framework setup.

## Tuning Lever x Vertical Matrix

| Lever | Legal | Medical | Financial | Code |
|-------|-------|---------|-----------|------|
| Domain embedding model | Critical | Critical | Helpful | Critical |
| Structure-aware chunking | Critical | Helpful | Critical | Critical |
| Metadata filtering | Critical | Critical | Critical | Helpful |
| Prompt engineering | Helpful | Critical | Critical | Helpful |
| RAFT | Helpful | Helpful | Helpful | Helpful |
| Domain-specific eval | Critical | Critical | Critical | Critical |

Not every lever matters equally. Legal and code RAG live or die by structure-aware chunking (you can't cite a subsection if your chunk split in the middle of it). Medical RAG lives or dies by metadata filtering and evidence grading (safety first). Financial RAG lives or dies by tabular preservation and numerical precision. Code RAG lives or dies by AST-aware chunking and dependency resolution.

## Code Implementation

### Legal Document Chunking (Section-Based)

```python
import re
from dataclasses import dataclass

@dataclass
class LegalChunk:
    statute: str
    section: str
    subsection: str | None
    text: str
    citation: str

def chunk_legal_document(text: str, statute_title: str) -> list[LegalChunk]:
    """Chunk a legal document by hierarchical section structure."""
    chunks = []
    # Split by section markers: "Sec. 1.", "Sec. 2.", etc.
    sections = re.split(r'(Sec\.\s+\d+\.)', text)
    # sections[1:] alternates between section header and section body
    for i in range(1, len(sections), 2):
        sec_header = sections[i].strip()
        sec_body = sections[i + 1] if i + 1 < len(sections) else ""
        # Split body into subsections: (a), (b), (c), etc.
        subsections = re.split(r'(\([a-z]\)\s)', sec_body)
        if len(subsections) <= 1:
            chunks.append(LegalChunk(
                statute=statute_title,
                section=sec_header,
                subsection=None,
                text=(sec_header + " " + sec_body).strip(),
                citation=f"{statute_title} {sec_header}"
            ))
        else:
            for j in range(1, len(subsections), 2):
                sub_header = subsections[j].strip()
                sub_body = subsections[j + 1] if j + 1 < len(subsections) else ""
                chunks.append(LegalChunk(
                    statute=statute_title,
                    section=sec_header,
                    subsection=sub_header,
                    text=(sec_header + " " + sub_header + " " + sub_body).strip(),
                    citation=f"{statute_title} {sec_header}({sub_header.strip('()')})"
                ))
    return chunks
```

### Code Chunking (AST-Based with Tree-Sitter)

```python
from tree_sitter import Language, Parser
import os

# Build the language parser
PY_LANGUAGE = Language("build/my-languages.so", "python")
parser = Parser()
parser.set_language(PY_LANGUAGE)

def chunk_code(source_code: str, file_path: str) -> list[dict]:
    """Chunk source code by function and class boundaries."""
    tree = parser.parse(bytes(source_code, "utf8"))
    chunks = []

    def traverse(node, lines, chunks):
        if node.type in ("function_definition", "class_definition",
                         "method_definition"):
            start = node.start_point[0]
            end = node.end_point[0]
            chunk_text = "\n".join(lines[start:end])

            # Extract the function/class name
            name_node = next(
                (ch for ch in node.children if ch.type == "identifier"), None
            )
            name = source_code[name_node.start_byte:name_node.end_byte] \
                   if name_node else "unknown"

            chunks.append({
                "type": node.type.replace("_definition", ""),
                "name": name,
                "file": file_path,
                "start_line": start + 1,
                "end_line": end + 1,
                "text": chunk_text,
            })

        for child in node.children:
            traverse(child, lines, chunks)

    traverse(tree.root_node, source_code.split("\n"), chunks)
    return chunks
```

## Interview Angle

- **"Your RAG system fails on a specialized legal corpus. Walk me through your debugging process."** — Start with retrieval quality: are chunks aligned to document structure? Check the embedding model — does it understand legal terminology? Audit metadata filtering — are jurisdiction and date filters applied? The root cause is almost always one of these three.
- **"How would you build a RAG system for medical question answering?"** — Start with safety. Terminology normalization (SNOMED, ICD mapping), evidence grading (rank RCTs above case studies), patient safety guardrails. The retrieval quality matters less than the safety layer on top.
- **"How does RAFT differ from standard RAG fine-tuning?"** — Standard fine-tuning trains on (query, answer) pairs. RAFT trains on (query, documents, answer) triples with oracle + distractor documents. The model learns to distinguish relevant from irrelevant context, not just to answer questions.
- **"When would you fine-tune the embedding model vs. the LLM itself?"** — Fine-tune the embedding model when retrieval quality is the bottleneck (wrong documents retrieved). Fine-tune the LLM via RAFT when retrieval is decent but the model can't distinguish relevant from irrelevant context.
- **"How do you chunk code for code RAG?"** — By function, class, and method boundaries using AST parsing (tree-sitter). Never by token count. Include dependency resolution — if a function calls function X, retrieve X too.
- **"How do you evaluate a financial RAG system?"** — Numerical precision within 0.1%, temporal accuracy (correct fiscal period), source attribution accuracy. Standard RAG metrics (NDCG, recall) are necessary but not sufficient — you need domain-specific quantitative metrics.
- **"What's the hardest part of legal RAG?"** — Citation chaining and temporal versioning. One statute references another, which references a case from 1985. And the statute may have been amended three times since. Multi-hop retrieval plus temporal filtering is the only way.
- **"Compare tuning levers by ROI for a new domain."** — If I had to pick two: domain-specific chunking (fixes the most fundamental problem) and metadata filtering (enables precision). Embedding fine-tuning is third. RAFT is last — it's powerful but expensive, and only matters when the first three are already solid.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does general-purpose RAG perform poorly on specialized corpora?", "options": ["Embedding models cannot handle long documents", "Generic embeddings lack domain vocabulary, naive chunking destroys structural boundaries, and metadata filtering is absent", "LLMs refuse to answer domain-specific questions", "Vector databases do not support domain-specific search"], "correct": 1, "explanation": "Three problems: vocabulary mismatch (embeddings dont know domain terms like MI for myocardial infarction), structure destruction (arbitrary token boundaries break legal sections or code functions), and missing metadata filters (cant filter by jurisdiction, evidence grade, or date)."}, {"question": "What is the primary safety requirement for medical RAG?", "options": ["Fast response time", "Evidence grading that ranks RCTs above case studies and expert opinion", "Support for PDF documents", "Integration with electronic health records"], "correct": 1, "explanation": "Evidence grading is critical because not all medical sources are equally reliable. The system must rank RCTs above case studies and flag the evidence level for every recommendation. This prevents surfacing weak evidence as if it were established fact."}, {"question": "In RAFT (Retrieval-Augmented Fine-Tuning), what is the purpose of including distractor documents in training examples?", "options": ["To increase the training dataset size", "To teach the model to distinguish relevant from irrelevant retrieved context", "To improve the embedding models retrieval quality", "To reduce the cost of fine-tuning"], "correct": 1, "explanation": "RAFT trains on (query, documents, answer) triples where the document set includes one oracle and several distractors. The model learns to attend to the relevant document and ignore noise, directly improving robustness to imperfect retrieval at inference time."}, {"question": "How should code be chunked for a code RAG system?", "options": ["By character count (500 tokens per chunk)", "By AST boundaries — function, class, and method", "By line count (50 lines per chunk)", "By import statements"], "correct": 1, "explanation": "Code should be chunked by AST boundaries (function, class, method) using a parser like tree-sitter. A function is a self-contained semantic unit. Splitting it across chunks destroys the context the LLM needs to understand its logic and dependencies."}, {"question": "Which tuning levers are most critical for legal RAG?", "options": ["Prompt engineering and RAFT", "Domain embedding model and structure-aware chunking", "Distractor documents and reranking", "Real-time data integration and numerical precision"], "correct": 1, "explanation": "Legal RAG lives or dies by structure-aware chunking (you must preserve statute/section/subsection hierarchy for citation accuracy) and domain-specific embedding models that understand legal terminology. These are non-negotiable."}]'></div>
<div class="flashcard-deck" data-deck-id="domain-specific-rag" data-cards='[{"front": "How does RAG need to be adapted for domain-specific applications?", "back": "Domain-specific RAG requires specialized embedding models (trained on domain corpora), custom chunking strategies (respecting domain document structure), domain-aware rerankers, and specialized retrieval strategies for domain-specific information needs."}, {"front": "What are the key considerations for RAG in the legal domain?", "back": "Long documents require hierarchical chunking. Citation accuracy is critical. Legal terminology needs specialized embedding models. Temporal filtering ensures only current laws are used. Metadata filtering by jurisdiction, court, and document type."}, {"front": "How does RAG work for medical/clinical applications?", "back": "Medical RAG requires HIPAA-compliant infrastructure, specialized medical embedding models (BioBERT, PubMedBERT), chunking that preserves clinical context, and careful evaluation to avoid harmful recommendations from incorrect retrieval."}, {"front": "What is Code-RAG and how does it differ from text RAG?", "back": "Code-RAG retrieves code snippets, documentation, and API references. It requires understanding code structure (functions, classes, modules), handling multiple programming languages, and retrieving code that is syntactically and semantically relevant."}, {"front": "How does RAG work for scientific literature?", "back": "Scientific RAG handles research papers with complex structure (abstract, methods, results, citations), mathematical notation, figures and tables, and specialized terminology. Chunking must preserve section context and citation relationships."}, {"front": "What are the challenges in financial domain RAG?", "back": "Time-sensitive data (stock prices, earnings reports) requires temporal filtering. Numerical accuracy is critical for tables and financial statements. Regulatory compliance adds constraints. Multi-entity and multi-period reasoning is common."}]'></div>


## Connections

- **→ [Chunking Strategies](chunking-strategies.md)**: Domain-aware chunking patterns for legal, medical, financial, and code corpora.
- **→ [Embedding Models](embedding-models.md)**: How to fine-tune embedding models on domain-specific data.
- **→ [Advanced RAG](advanced-rag.md)**: Multi-hop retrieval for citation chaining in legal and code RAG.
- **→ [Agentic RAG](agentic-rag.md)**: Safety guardrails and structured patient data integration for medical RAG.
- **→ [RAG vs. Fine-Tuning](../comparisons/rag-vs-fine-tuning.md)**: When to fine-tune vs. when to use RAG in domain-specific settings.
- **→ [RAG Evaluation](rag-evaluation.md)**: Setting up domain-specific evaluation pipelines with expert annotations.
- **→ [Cache-Augmented Generation](cache-augmented-generation.md)**: Alternative approach for stable, bounded domain corpora.

