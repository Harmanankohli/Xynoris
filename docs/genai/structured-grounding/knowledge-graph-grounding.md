---
title: Knowledge Graph Grounding
tags:
  - genai
  - structured-grounding
  - knowledge-graphs
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Knowledge Graph Grounding

## TL;DR

Knowledge graphs (KGs) provide explicit entity-relationship structure that vector similarity cannot capture. When an LLM needs to answer multi-hop questions ("Who manages the team that built the feature that caused the outage?"), KG grounding traverses structured relationships instead of relying on semantic similarity. The pipeline is: **entity extraction from query → subgraph retrieval → context serialization → LLM generation**. Microsoft's GraphRAG extends this with community summaries for global queries.

**Interview key**: KG grounding is the answer when vector RAG fails on relationship-heavy questions — know when to reach for it and when it's overkill.

???+ eli5 "🧸 Explain Like I'm 5"
    Vector search finds similar text. Knowledge graphs map relationships between things. "Who caused the outage?" might not appear in any single document — but the graph connects: engineer → committed code → broke service → caused outage. You can follow that chain. It's like a detective's pinboard with photos connected by strings: each string is a relationship, and multi-hop questions are traced by following strings from one photo to the next.

---

## Intuition — The Detective's Pinboard

Imagine a detective investigating a case. Documents (vector RAG) give them a pile of reports to read. A knowledge graph gives them a pinboard with photos of suspects, strings connecting relationships, and handwritten notes on each connection. The detective can trace paths: "Suspect A worked with Suspect B, who owns the company that received the payment."

The graph is the pinboard. Entities are the photos. Relationships are the strings. Multi-hop reasoning is tracing the strings from one photo to another. The LLM is the detective who interprets what the path means.

---

```mermaid
erDiagram
    ENTITY ||--o{ RELATIONSHIP : participates
    RELATIONSHIP ||--|| ENTITY : connects_to
    RELATIONSHIP ||--o{ PROPERTY : has
    ENTITY {
        string id PK
        string label
        string type
    }
    RELATIONSHIP {
        string id PK
        string subject_id FK
        string predicate
        string object_id FK
        float weight
    }
    PROPERTY {
        string id PK
        string relation_id FK
        string key
        string value
    }
```

## How It Works

### 1. Knowledge Graph Structure

A KG stores entities (nodes) and relationships (edges):

```text
(Entity: Project Alpha) --[built_by]--> (Entity: Team Beta)
(Entity: Team Beta)    --[managed_by]--> (Entity: Sarah Chen)
(Entity: Sarah Chen)   --[reports_to]--> (Entity: VP Engineering)
```

Each entity and relationship can have properties:

```python
# Example KG triples with properties
triples = [
    {
        "subject": ("Project Alpha", {"type": "project", "status": "active"}),
        "predicate": "built_by",
        "object": ("Team Beta", {"type": "team", "size": 12})
    },
    {
        "subject": ("Team Beta", {"type": "team"}),
        "predicate": "managed_by",
        "object": ("Sarah Chen", {"type": "person", "role": "engineering_manager"})
    }
]
```

### 2. Entity Extraction from Queries

The first step is identifying which entities the user is asking about:

```mermaid
flowchart TD
    Q["Who manages the team that built Project Alpha?"] → EE[Entity Extraction]
    EE →|Extracted: "Project Alpha"| LR[Lookup in KG]
    LR → SG[Subgraph Retrieval]
    SG →|Project Alpha → Team Beta → Sarah Chen| CS[Context Serialization]
    CS → LLM[LLM Generation]
    LLM → A["Sarah Chen manages Team Beta, which built Project Alpha."]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Entity extraction methods:
- **NER (Named Entity Recognition)**: Standard NLP models identify entities in text
- **LLM-based extraction**: Ask the LLM to extract entities and their types
- **Fuzzy matching**: Handle variations ("Proj Alpha" → "Project Alpha")

### 3. Subgraph Retrieval

Once entities are identified, retrieve the relevant subgraph. Common strategies:

| Strategy | Description | Use Case |
|----------|-------------|----------|
| $k$-hop expansion | Retrieve all nodes within $k$ hops of seed entities | General multi-hop questions |
| Path finding | Find shortest paths between two entities | "Connection between A and B" |
| Neighborhood filtering | Retrieve only specific relationship types | "Who does X report to?" |
| Community detection | Retrieve the community cluster containing the entity | Global/local queries |

### 4. GraphRAG (Microsoft)

GraphRAG builds on traditional KG grounding with two innovations:

**Community summaries**: Cluster the KG into communities using graph algorithms (e.g., Leiden). Generate an LLM summary for each community. When a query is global ("What are the main themes across all projects?"), use community summaries as context instead of traversing the entire graph.

**Map-reduce for global queries**:
1. **Map**: For each community summary, generate an intermediate answer
2. **Reduce**: Combine all intermediate answers into a final global answer

This enables queries that would be impossible with local subgraph retrieval alone.

### 5. Query Strategies

```python
def kg_grounding_answer(question: str, kg) -> str:
    # 1. Extract entities
    entities = extract_entities(question)  # e.g., ["Project Alpha"]
    
    # 2. Retrieve subgraph (2-hop expansion)
    subgraph = kg.expand(entities, hops=2)
    
    # 3. Serialize subgraph as context
    context = serialize_triples(subgraph)
    # "Project Alpha --built_by--> Team Beta (size: 12)
    #  Team Beta --managed_by--> Sarah Chen (role: engineering_manager)"
    
    # 4. Generate answer
    prompt = f"""Answer the question using only the relationships below.
    
Relationships:
{context}

Question: {question}
Answer:"""
    
    return llm.generate(prompt)
```

---

## Code Implementation

### Building a KG from Documents with LLM Extraction

```python
from openai import OpenAI

client = OpenAI()

def extract_triples(text: str) -> list[dict]:
    """Extract subject-predicate-object triples from text using an LLM."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Extract all entity relationships as JSON triples with 'subject', 'predicate', and 'object' fields. Return a JSON array."},
            {"role": "user", "content": text}
        ],
        response_format={"type": "json_object"},
        temperature=0.0
    )
    import json
    result = json.loads(response.choices[0].message.content)
    return result.get("triples", result.get("relationships", []))

# Example
text = "Project Alpha was built by Team Beta, which is managed by Sarah Chen."
triples = extract_triples(text)
# [
#   {"subject": "Project Alpha", "predicate": "built_by", "object": "Team Beta"},
#   {"subject": "Team Beta", "predicate": "managed_by", "object": "Sarah Chen"}
# ]
```

### Subgraph Retrieval with NetworkX

```python
import networkx as nx

def build_graph(triples: list[dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    for t in triples:
        G.add_edge(t["subject"], t["object"], relation=t["predicate"])
    return G

def retrieve_subgraph(G: nx.DiGraph, seed_entities: list[str], hops: int = 2) -> list[dict]:
    """Retrieve all triples within k hops of seed entities."""
    subgraph_nodes = set(seed_entities)
    frontier = set(seed_entities)
    
    for _ in range(hops):
        next_frontier = set()
        for node in frontier:
            for neighbor in G.successors(node):
                next_frontier.add(neighbor)
            for neighbor in G.predecessors(node):
                next_frontier.add(neighbor)
        subgraph_nodes.update(next_frontier)
        frontier = next_frontier
    
    # Extract triples for subgraph
    subgraph = []
    for u, v, data in G.subgraph(subgraph_nodes).edges(data=True):
        subgraph.append({"subject": u, "predicate": data["relation"], "object": v})
    return subgraph
```

---

## Interview Angle

- **"When would you use a knowledge graph instead of vector RAG?"** — when questions require multi-hop relationship reasoning ("who manages X", "what connects A to B"), explicit provenance tracking, or traversing structured entity relationships that semantic similarity cannot express.
- **"How do you build a knowledge graph from unstructured documents?"** — LLM-based triple extraction (NER + relation extraction), entity resolution (deduplication), schema design (ontology), and incremental updates. Mention cost and quality challenges.
- **"What is GraphRAG and how does it differ from standard KG grounding?"** — Microsoft's approach: graph community detection + LLM-generated community summaries. Enables global queries ("summarize all themes") that local subgraph retrieval cannot answer. Uses map-reduce over communities.
- **"How do you handle multi-hop questions?"** — extract seed entities, expand $k$ hops in the graph, serialize the subgraph as context, and let the LLM reason over the relationships. Limit hops to control context size.
- **"What are the limitations of knowledge graph grounding?"** — construction cost (extracting triples from documents is expensive), maintenance burden (entities change), coverage gaps (not everything is in the graph), and brittleness to schema changes.
- **"How do you serialize a subgraph for an LLM?"** — convert triples to natural language sentences or structured text. Include entity types and relationship properties. Keep it concise — too many triples overwhelm the context window.
- **"When would you use Cypher/SPARQL generation vs. subgraph retrieval?"** — query language generation (like text-to-SQL for graphs) is powerful for complex traversals but requires schema knowledge. Subgraph retrieval is simpler and more robust for straightforward multi-hop questions.

---

## Common Mistakes

- **Building a KG when you don't need one.** If questions are mostly single-hop or document-level, vector RAG is simpler and cheaper. KGs justify their cost for multi-hop relationship reasoning.
- **No entity resolution.** "Sarah Chen", "S. Chen", and "sarah.chen@company.com" should resolve to one entity. Without resolution, the graph has duplicate nodes and broken paths.
- **Unbounded graph traversal.** Expanding too many hops produces enormous subgraphs that overwhelm the context window. Limit to 2-3 hops and filter by relationship relevance.
- **Ignoring graph maintenance.** Entities change — people switch teams, projects get renamed. Without incremental updates, the graph becomes stale and produces wrong answers.
- **Poor context serialization.** Dumping raw triples as JSON is hard for LLMs to parse. Convert to natural language sentences: "Project Alpha was built by Team Beta" is much clearer than `{"s": "Project Alpha", "p": "built_by", "o": "Team Beta"}`.
- **Over-relying on LLM extraction quality.** LLM-based triple extraction is imperfect — it misses relationships and hallucinates others. Always validate extracted triples against a schema.

---

## Connections

- **→ [RAG Fundamentals](../rag/rag-fundamentals.md)**: Vector RAG and KG grounding are complementary. Use RAG for document-level questions, KG for relationship reasoning. Combine them for comprehensive coverage.
- **→ [Tool Use & Function Calling](../agentic-systems/tool-use.md)**: KG traversal can be implemented as a tool (`query_kg(entity, relationship_type)`) in an agentic system.
- **→ [Text-to-SQL](text-to-sql.md)**: When relationships are stored in relational tables (join tables, foreign keys), text-to-SQL may be simpler than building a separate KG.
- **→ [Hybrid Retrieval Architectures](hybrid-retrieval-architectures.md)**: KG grounding is one source in a hybrid system. The router sends relationship-heavy queries to the KG and analytical queries elsewhere.
- **→ [API-as-Retrieval](api-as-retrieval.md)**: Some entity data is better served by APIs (real-time org charts, live project status) than a static KG.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the primary advantage of knowledge graph grounding over vector RAG for multi-hop questions?",
    "options": [
      "KGs are always faster to query than vector stores",
      "KGs explicitly store entity relationships that can be traversed, while vector similarity cannot express structured connections",
      "KGs do not require an LLM to generate answers",
      "KGs can store unstructured text documents"
    ],
    "correct": 1,
    "explanation": "Knowledge graphs explicitly represent entities and relationships as structured edges. Multi-hop questions like &#39;who manages the team that built X&#39; require traversing these relationships. Vector RAG retrieves chunks by semantic similarity, which cannot express or traverse structured entity connections."
  },
  {
    "question": "What problem does Microsoft&#39;s GraphRAG community summary approach solve?",
    "options": [
      "How to build a KG from scratch",
      "How to answer global queries that require information from across the entire graph, not just a local subgraph",
      "How to reduce the cost of LLM calls",
      "How to replace vector RAG entirely"
    ],
    "correct": 1,
    "explanation": "Standard KG grounding retrieves a local subgraph around seed entities, which fails for global queries like &#39;what are the main themes across all projects.&#39; GraphRAG clusters the graph into communities, generates LLM summaries for each, and uses a map-reduce approach to answer global questions from these summaries."
  },
  {
    "question": "Why is entity resolution important when building knowledge graphs?",
    "options": [
      "It makes the graph look cleaner visually",
      "It prevents duplicate nodes for the same real-world entity, ensuring paths are not broken by naming variations",
      "It is only needed for graphs with more than 1 million entities",
      "It converts entity names to lowercase for consistency"
    ],
    "correct": 1,
    "explanation": "Without entity resolution, &#39;Sarah Chen&#39;, &#39;S. Chen&#39;, and &#39;sarah.chen@company.com&#39; become separate nodes. This breaks multi-hop traversal — a path through &#39;Sarah Chen&#39; won&#39;t connect to a path through &#39;S. Chen&#39;. Resolution merges these into one entity, preserving graph connectivity."
  },
  {
    "question": "When should you choose knowledge graph grounding over text-to-SQL for relationship queries?",
    "options": [
      "Always, because KGs are more accurate than SQL",
      "When relationships are complex, multi-hop, and better represented as a graph than as join tables in a relational schema",
      "Only when you have fewer than 100 entities",
      "When the database does not support SQL"
    ],
    "correct": 1,
    "explanation": "If relationships are already stored in relational tables with foreign keys, text-to-SQL can handle them. But when relationships are complex, multi-hop, and require traversal reasoning (A→B→C→D), a graph structure is more natural and efficient. The choice depends on the data shape and query patterns."
  },
  {
    "question": "What is the recommended approach for serializing a subgraph as LLM context?",
    "options": [
      "Dump raw RDF triples in N-Triples format",
      "Convert triples to natural language sentences that are easy for the LLM to parse and reason over",
      "Serialize the entire graph as a JSON object",
      "Use binary encoding for efficiency"
    ],
    "correct": 1,
    "explanation": "Natural language sentences like &#39;Project Alpha was built by Team Beta, which is managed by Sarah Chen&#39; are much easier for LLMs to reason over than raw structured formats. Keep the serialization concise and include entity types and relationship properties for context."
  }
]'></div>
<div class="flashcard-deck" data-deck-id="knowledge-graph-grounding" data-cards='[{"front": "What is knowledge graph grounding and how does it differ from text retrieval?", "back": "Knowledge graph grounding retrieves structured facts from a knowledge graph (entities, relations, attributes) rather than unstructured text chunks. It enables precise, multi-hop reasoning over structured data with explicit relationships."}, {"front": "What are the main approaches to grounding LLMs in knowledge graphs?", "back": "Linearization converts KG triples to text for standard RAG. Graph-aware embedding uses graph neural networks for retrieval. Structured prompting includes schema information. Graph traversal executes multi-hop queries step by step."}, {"front": "How does GraphRAG work?", "back": "Documents are processed to extract entities and relationships, building a knowledge graph. At query time, relevant subgraphs are retrieved and used as context. GraphRAG enables multi-hop reasoning and aggregating information across documents."}, {"front": "What is the difference between node-level and subgraph-level retrieval?", "back": "Node-level retrieves individual entities or triples. Subgraph-level retrieves connected structures (e.g., all entities within 2 hops of a seed entity). Subgraph retrieval preserves relationship context but is more expensive."}, {"front": "How do you evaluate knowledge graph grounding?", "back": "QA accuracy on KG-based benchmarks (WebQuestions, ComplexWebQuestions), hit rate for entity retrieval, path accuracy for multi-hop queries, and faithfulness of generated answers to the retrieved KG facts."}, {"front": "What are the scalability challenges for KG grounding?", "back": "Large KGs with millions of entities require efficient indexing (graph partitioning, entity embeddings). Multi-hop traversal over large graphs is exponentially expensive. Approximation techniques like beam search over paths help manage cost."}]'></div>

