---
title: Federated / Privacy-Preserving RAG
tags:
  - genai
  - rag
  - privacy
  - federated
  - security
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Federated / Privacy-Preserving RAG

## TL;DR

Healthcare, finance, legal, and defense can't centralize sensitive data into a single vector store. Federated RAG solves this with a query fan-out pattern: send the query to multiple siloed retrieval systems, merge results at the application layer, and never move the source data. On top of that, privacy-preserving techniques — differential privacy for embeddings, PII redaction pipelines, and access control metadata filtering — keep sensitive information contained even during retrieval. The hard trade-off is recall vs. privacy: tighter access controls inevitably miss relevant documents the user isn't cleared to see.

## Intuition

Imagine a hospital system with clinics in three cities. No clinic can send patient records to a central database — that would violate HIPAA. But a doctor needs to check whether a patient has been prescribed a conflicting medication across all three clinics. Federated RAG sends the query to each clinic's local retrieval system, gathers the results, merges them, and surfaces only what the doctor is authorized to see. The data never leaves each clinic's boundary unless the privacy rules say it's okay. This is the core pattern: query fans out, results fan in, data stays put.

## How It Works

### Federated Retrieval Patterns

**Query fan-out:** Send the user's query to multiple independent retrieval systems (by department, region, or data domain). Each silo retains full data sovereignty — it performs its own vector search and returns only the retrieved text and relevance scores. The application layer merges, deduplicates, and re-ranks the combined results.

**Federated embedding:** Each silo embeds its own data using its own embedding model (shared or local). The query embedding is sent to each silo; only relevance scores cross the boundary initially. If the user has access, the actual document text is returned. This minimizes data exposure.

**Hub-and-spoke:** A central query router maintains a registry of available silos and their access policies. The router fans out queries to the appropriate spokes, collects results, applies global access filtering, and returns the merged response. The central hub stores no document data — only routing metadata.

### Privacy Techniques for RAG

**Differential privacy for embeddings:** Before indexing, add calibrated noise to each embedding vector. This prevents membership inference attacks — an attacker can't determine whether a specific document was in the training corpus by observing embedding similarity. The privacy budget $\epsilon$ controls the noise scale: smaller $\epsilon$ (more noise) gives stronger privacy but reduces retrieval quality.

$$\mathbf{e}' = \mathbf{e} + \mathcal{N}(0, \sigma^2 \cdot I) \quad \text{where} \quad \sigma \propto \frac{1}{\epsilon}$$

???+ eli5 "🧸 Explain Like I'm 5"
    To protect the privacy of documents in a RAG index, add Gaussian noise to each embedding
    vector before storing it. The noise e' = e + N(0, σ²·I) shifts the embedding to a random
    nearby point. Because the noise is random, an attacker can't reverse-engineer the exact
    document from the noisy embedding. The standard deviation σ controls how much noise: σ ∝ 1/ε,
    where ε is the privacy budget. Smaller ε = more noise = stronger privacy but noisier
    similarity search. The tradeoff: too much noise and unrelated documents get retrieved; too
    little and membership inference attacks can still identify if a document was indexed.

**PII redaction pipeline:** Before indexing, run NER to detect and redact personally identifiable information (names, SSNs, email addresses, phone numbers). Replace with placeholders: `[NAME]`, `[EMAIL]`, `[PHONE]`. At query time, if the user is authorized, the LLM can regenerate the original values from context. If not, the redacted version surfaces.

**Access control at retrieval time:** Every document gets metadata tags: `department`, `clearance_level`, `role`. At query time, the user's permissions are evaluated, and documents the user can't see are filtered out of the retrieval results. This can happen before retrieval (filtered search) or after (result filtering).

### Architecture Patterns

**Per-tenant isolation:** Each customer or department gets their own vector DB namespace or collection. The query router selects which namespace to query based on the user's tenant membership. This is the strongest isolation — one tenant can never see another's data.

**Row-level security:** A single vector DB with ACL metadata attached to each document. Query appends a metadata filter: `access_level <= user.clearance AND department IN user.departments`. Simpler to operate than many isolated databases, but the ACL logic is more complex and cross-tenant data is co-located.

### Regulatory Considerations

| Regulation | Key Requirement | RAG Implication |
|---|---|---|
| GDPR | Right to deletion | Vector DB must support deleting individual documents and their embeddings |
| HIPAA | Data residency, audit trail | Federated architecture ensures PHI stays within jurisdiction; log every access |
| SOC 2 | Access controls, encryption | Metadata filtering for role-based access; encrypt embeddings at rest |

## Visual Explanation

```mermaid
graph TD
    User[User Query] --> Auth{Authentication / ACL Check}
    Auth -->|Pass| Router[Query Router]

    subgraph Silo_1[Department A - Vector DB]
        VDB1[(Local Index)]
        ACL1[Access Policies]
    end

    subgraph Silo_2[Department B - Vector DB]
        VDB2[(Local Index)]
        ACL2[Access Policies]
    end

    subgraph Silo_3[Department C - Vector DB]
        VDB3[(Local Index)]
        ACL3[Access Policies]
    end

    Router -->|Fan-out| VDB1
    Router -->|Fan-out| VDB2
    Router -->|Fan-out| VDB3

    VDB1 --> ACL1
    VDB2 --> ACL2
    VDB3 --> ACL3

    ACL1 -->|Filtered results| Merger(Merge & Re-rank)
    ACL2 --> Merger
    ACL3 --> Merger

    Merger --> Redact{PII Redaction}
    Redact --> LLM[LLM Generation]
    LLM --> Response[Response to User]

    Audit[(Audit Log)] -.->|Log every access| Router

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

**Differentially private embedding:**

$$\mathbf{e}' = \mathbf{e} + \mathcal{N}(0, \sigma^2 \cdot I)$$


Add isotropic Gaussian noise to the embedding vector before indexing. The privacy budget $\epsilon$ determines the noise scale.

???+ eli5 "🧸 Explain Like I'm 5"
    Differential privacy for embeddings hides a document while still letting search find it. Picture writing your secret recipe and, before storing it, sprinkling a little confetti over each word — enough that a spy can't read the exact ingredients, but you can still tell what the recipe is. That is exactly what we do to each embedding vector: add a small, carefully measured amount of random Gaussian noise. The privacy budget sets how much confetti to add — a smaller budget means stronger privacy but a fuzzier search.

| Symbol | Meaning |
|---|---|
| $\mathbf{e}$ | original embedding vector |
| $\sigma$ | noise scale (higher = more privacy, less accuracy) |
| $I$ | identity matrix (same noise variance per dimension) |

**Mini-example:** An embedding of dimension 768 with $\sigma = 0.1$. Each dimension gets noise drawn from $\mathcal{N}(0, 0.01)$. Cosine similarity between two embeddings changes by ~5-10% on average. At $\sigma = 0.5$, similarity changes by ~25-40% — stronger privacy but retrieval quality degrades noticeably.

**Privacy-accuracy trade-off:**

$$\text{Recall@k}(\epsilon) = \text{Recall@k}(\infty) - \alpha \cdot \frac{1}{\epsilon}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


As the privacy budget $\epsilon$ decreases (more privacy), recall drops by a factor proportional to $1/\epsilon$. The constant $\alpha$ depends on the embedding dimension and data distribution. For most practical systems $\epsilon$ between 1 and 10 balances privacy and utility.

## Code Implementation

```python
from typing import Any
from openai import OpenAI
import numpy as np

client = OpenAI()

# --- Simulated vector DB silo ---
class VectorSilo:
    """A siloed vector store with access control."""

    def __init__(
        self,
        name: str,
        documents: list[dict[str, Any]],
        embed_model: str = "text-embedding-3-small",
    ):
        self.name = name
        self.embed_model = embed_model
        self.index: dict[str, dict] = {}
        for doc in documents:
            self._index_document(doc)

    def _index_document(self, doc: dict) -> None:
        response = client.embeddings.create(
            model=self.embed_model,
            input=[doc["text"]],
        )
        doc_id = doc.get("id", str(hash(doc["text"])))
        self.index[doc_id] = {
            "text": doc["text"],
            "embedding": response.data[0].embedding,
            "department": doc.get("department", "general"),
            "clearance": doc.get("clearance", 0),
        }

    def query(
        self, query_emb: list[float], user: dict[str, Any], top_k: int = 5
    ) -> list[dict]:
        """Retrieve with access control filtering."""
        q_emb = np.array(query_emb)
        candidates = []

        for doc_id, doc_data in self.index.items():
            # Access control: check clearance
            if doc_data["clearance"] > user.get("clearance", 0):
                continue
            if (
                doc_data["department"] != "general"
                and doc_data["department"] != user.get("department")
            ):
                continue

            score = np.dot(doc_data["embedding"], q_emb)
            candidates.append({
                "doc_id": doc_id,
                "text": doc_data["text"],
                "score": float(score),
                "department": doc_data["department"],
            })

        candidates.sort(key=lambda x: -x["score"])
        return candidates[:top_k]

# --- Federated RAG ---
class FederatedRAG:
    """Query fan-out to multiple silos with merging."""

    def __init__(self, silos: list[VectorSilo]):
        self.silos = silos

    def query(self, user_query: str, user: dict[str, Any], top_k_per_silo: int = 3) -> str:
        # Embed query once
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=[user_query],
        )
        q_emb = response.data[0].embedding

        # Fan-out
        all_results = []
        for silo in self.silos:
            results = silo.query(q_emb, user, top_k=top_k_per_silo)
            all_results.extend(results)

        # Merge and re-rank
        all_results.sort(key=lambda x: -x["score"])
        merged = all_results[:5]
        context = "\n\n".join(
            f"[{r['department']}] {r['text']}" for r in merged
        )

        # Generate
        generation = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": f"Answer using this context:\n\n{context}\n\nQuery: {user_query}",
            }],
        )
        return generation.choices[0].message.content

# --- PII Redaction Pipeline ---
import re

PII_PATTERNS = {
    "EMAIL": r"\b[\w.]+@[\w.]+\.\w+\b",
    "PHONE": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
}

def redact_pii(text: str) -> str:
    """Replace PII with placeholders before indexing."""
    for label, pattern in PII_PATTERNS.items():
        text = re.sub(pattern, f"[{label}]", text)
    return text

def index_with_redaction(documents: list[dict]) -> list[dict]:
    """Index pipeline with PII redaction."""
    for doc in documents:
        doc["text"] = redact_pii(doc["text"])
    return documents
```

## Interview Angle

- **"How do you build a RAG system for data that can't be centralized?"** — Use federated retrieval: fan out the query to each silo's local vector store, merge results at the application layer, and never move the source data. Each silo retains sovereignty over its data.
- **"How do you enforce access control in a RAG system?"** — Per-tenant isolation (separate namespaces per tenant) or row-level security (metadata filtering in a shared index). Row-level is simpler to operate; per-tenant is stronger isolation.
- **"How do you handle GDPR right to deletion in a vector DB?"** — You need a vector DB that supports deleting individual documents and recomputing the index incrementally. Most vector DBs support point deletion, but some require full re-indexing after deletions.
- **"What is differential privacy for embeddings?"** — Add calibrated Gaussian noise to embedding vectors before indexing. This prevents membership inference attacks but reduces retrieval accuracy. Trade-off is controlled by the privacy budget $\epsilon$.
- **"How do you prevent PII from appearing in RAG responses?"** — Redact PII before indexing — run NER and replace sensitive spans with placeholders. For authorized users, regenerate the original values from context during generation.
- **"How do you merge results from multiple silos with different embedding models?"** — Normalize all scores to the same range (e.g., min-max scaling per silo) before merging. Better yet, use the same embedding model across all silos if possible. If not, use a cross-encoder reranker on the merged set to produce comparable scores.

## Common Follow-Up Questions

1. How do you handle data residency requirements when silos are in different regions?
2. What happens when one silo is down during federated retrieval?
3. How do you audit access to documents across federated silos?
4. How do you handle query routing when the same document exists in multiple silos?
5. What embedding model should silos share vs. keep local?

## Common Mistakes

- **Fan-out to every silo for every query.** Not all silos are relevant. Maintain a routing table so you only query silos likely to contain the answer. Metadata filtering or a lightweight classifier can decide which silos to hit.
- **Assuming all silos use the same embedding model.** Cross-silo score comparison is unreliable if models differ. Normalize scores per silo or apply a cross-encoder reranker on the merged set.
- **Storing PII in embeddings.** Embeddings can encode personally identifiable information. Redact PII before embedding, or apply differential privacy to the embeddings. An attacker with access to the vector DB can extract embedding vectors and potentially reverse-engineer sensitive content.
- **Not logging access across silos.** Compliance requires audit trails. Log every query and which silos it hit, what was returned, and to whom. Build this into the query router.
- **Ignoring latency of fan-out.** Querying 10 silos in sequence adds 10x latency. Query them in parallel and set per-silo timeouts. The merge step should start as soon as the first results arrive, not wait for all silos.

## System Design Angle

**Latency budget:**
- Query embedding: ~100ms
- Fan-out to 5 silos (parallel): ~200ms (each silo's vector search)
- Merge + re-rank: ~50ms
- PII redaction: ~50ms
- LLM generation: ~1-3s
- Total: ~1.5-3.5s

**Cost model:**
- Per-silo vector DB: each costs separately (e.g., 5 silos × $500 = $2500/month).
- Query embedding: 1 shared call per query.
- Generation: 1 LLM call per query.
- Total: roughly $0.01-0.03 per query depending on context size.

**Scaling:**
- Query router: stateless, horizontally scalable.
- Per-silo vector DB: scales independently.
- Merge layer: scales with number of silos.

**When to use federated vs. centralized RAG:**
- **Federated:** Data must not leave its jurisdiction (HIPAA, GDPR, internal policy). Or data is distributed across independent systems that can't be consolidated.
- **Centralized:** Data can be aggregated. Simpler, lower latency, easier to operate. Only one index to maintain.

## Connections

- **→ [Vector Databases](vector-databases.md)**: Per-tenant isolation and metadata filtering are vector DB features.
- **→ [ML Fundamentals: Privacy-Preserving ML](../../ml-fundamentals/privacy-preserving-ml.md)**: Differential privacy for embeddings, membership inference, and PII techniques.
- **→ [ML System Design: Privacy and Compliance](../../ml-system-design/infrastructure/privacy-and-compliance.md)**: Regulatory frameworks (GDPR, HIPAA, SOC 2) and their architectural implications.
- **→ [RAG Fundamentals](rag-fundamentals.md)**: The base RAG pipeline that federated retrieval extends.
- **→ [Guardrails & Safety: Hallucination Detection](../guardrails-safety/hallucination-detection.md)**: Redaction can introduce hallucinations — detect and flag if the LLM fabricates redacted information.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core pattern of federated RAG?", "options": ["Centralizing all data into a single vector DB for consistency", "Fanning out queries to multiple siloed retrieval systems and merging results, keeping each silos data sovereign", "Using a single LLM to generate answers without retrieval", "Encrypting all documents before they enter the vector DB"], "correct": 1, "explanation": "Federated RAG sends the query to multiple independent retrieval systems, each of which retains data sovereignty. Only the query and relevance scores cross boundaries initially, and the application layer merges and re-ranks the results. The source data never leaves its jurisdiction."}, {"question": "What is the purpose of adding Gaussian noise to embeddings before indexing?", "options": ["To compress the embedding size", "To provide differential privacy and prevent membership inference attacks", "To speed up vector search", "To make embeddings compatible with different similarity metrics"], "correct": 1, "explanation": "Adding calibrated Gaussian noise to embeddings provides differential privacy. Even if an attacker gains access to the vector DB, they cannot determine whether a specific document was used to train or index the system — the noise obscures individual contributions while preserving aggregate retrieval quality."}, {"question": "What is the difference between per-tenant isolation and row-level security in a RAG system?", "options": ["They are the same thing", "Per-tenant isolation gives each tenant their own vector DB namespace; row-level security uses a shared index with ACL metadata filtering", "Row-level security is always faster than per-tenant isolation", "Per-tenant isolation cannot support access control"], "correct": 1, "explanation": "Per-tenant isolation creates separate namespaces or collections for each tenant, providing the strongest data separation. Row-level security stores all data in a single index but attaches ACL metadata (department, clearance level) to each document and filters at query time. Per-tenant is stronger isolation; row-level is simpler to operate."}, {"question": "Why should PII be redacted before embedding, not just during generation?", "options": ["Embedding after generation is not possible", "Embeddings can encode personally identifiable information; an attacker with access to the vector DB could reverse-engineer sensitive content from the embedding vectors", "PII redaction after embedding is computationally more expensive", "Embedding models cannot process text with PII"], "correct": 1, "explanation": "Embeddings are dense vector representations that can encode semantic information, including personally identifiable information. If an attacker gains access to the vector DB, they could potentially reverse-engineer embeddings to recover sensitive content. Redacting PII before embedding ensures the stored representation never contains sensitive information."}]'></div>
<div class="flashcard-deck" data-deck-id="federated-privacy-rag" data-cards='[{"front": "What is federated RAG and when is it needed?", "back": "Federated RAG retrieves from multiple distributed data sources without centralizing the data. Needed when data cannot leave its source due to privacy regulations (HIPAA, GDPR), competitive sensitivity, or organizational boundaries."}, {"front": "How does secure retrieval work without exposing data?", "back": "Techniques include on-device retrieval (query goes to each data source, each returns results without exposing full corpus), encrypted search (homomorphic encryption or secure multiparty computation), and differential privacy for rankings."}, {"front": "What is the trade-off between privacy and retrieval quality in federated RAG?", "back": "Privacy-preserving techniques reduce retrieval quality. On-device retrieval has limited search scope. Encrypted search is computationally expensive. Differential privacy adds noise to rankings. The degree of privacy vs quality is a tunable parameter."}, {"front": "How does federated RAG handle different data schemas across sources?", "back": "Each source can use its own embedding model and chunking strategy. A federation layer normalizes results into a common format, handles schema mapping, and merges results from heterogeneous sources."}, {"front": "What are the latency implications of federated RAG?", "back": "Each federated query fans out to multiple sources and waits for the slowest source to respond. Parallel fan-out reduces wall-clock time but increases total compute. Caching common queries and async result combination help manage latency."}, {"front": "How do you audit a federated RAG system for compliance?", "back": "Access logs for each data source, data processing agreements between parties, anonymization verification, differentially private query tracking, and periodic privacy audits. Each source maintains sovereignty over its data and logs."}]'></div>


