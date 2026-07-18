---
title: Text-to-SQL
tags:
  - genai
  - structured-grounding
  - text-to-sql
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Text-to-SQL

## TL;DR

Text-to-SQL translates natural language questions into SQL queries, enabling non-technical users to query relational databases. The core pipeline is: **user question → schema retrieval → SQL generation → execution → result interpretation → natural language answer**. Key challenges include large schemas (1000+ tables), complex query decomposition, hallucinated schema elements, and self-correction on execution errors.

**Interview key**: "Design a natural language interface to an analytics database with 500 tables" is a standard system design question. The answer lives here — schema representation, retrieval, generation, and self-correction.

???+ eli5 "🧸 Explain Like I'm 5"
    Text-to-SQL lets someone ask "show me all orders over $500 last month" and get the answer — without knowing SQL. The AI translates the English question into a database query, runs it, and explains the result in plain English. The hard part: databases have hundreds of tables with technical names, queries can get complex, and the AI might hallucinate a table that doesn't exist. The fix is self-correction: if the query fails, try again with a better one.

---

## Intuition — The Translator at a Foreign Hospital

Imagine you speak English but need medical records from a hospital where everything is filed in Japanese, organized by department codes you've never seen. A translator (text-to-SQL system) needs three things: a map of the filing system (schema), fluency in both languages (NL understanding + SQL generation), and the ability to fix mistakes when the clerk says "that file doesn't exist" (self-correction).

The schema is the filing system. The LLM is the translator. The database is the filing cabinet. Self-correction is asking the clerk again with a better attempt.

---

```mermaid
erDiagram
    CUSTOMER ||--o{ ORDER : places
    ORDER ||--|{ ORDER_ITEM : contains
    PRODUCT ||--o{ ORDER_ITEM : listed_in
    CUSTOMER {
        int customer_id PK
        string name
        string email
        date signup_date
    }
    ORDER {
        int order_id PK
        int customer_id FK
        date order_date
        decimal total_amount
        string status
    }
    ORDER_ITEM {
        int item_id PK
        int order_id FK
        int product_id FK
        int quantity
        decimal unit_price
    }
    PRODUCT {
        int product_id PK
        string name
        string category
        decimal price
    }
```

## How It Works

### 1. Schema Representation

The LLM needs to understand the database structure. Three common representations:

**DDL (Data Definition Language)** — the CREATE TABLE statements:

```sql
CREATE TABLE orders (
    order_id INT PRIMARY KEY,
    customer_id INT REFERENCES customers(customer_id),
    order_date DATE,
    total_amount DECIMAL(10,2),
    status VARCHAR(20)
);
```

**Column descriptions** — natural language metadata:

```text
orders.customer_id → foreign key to customers table
orders.status → one of: 'pending', 'shipped', 'delivered', 'cancelled'
orders.total_amount → order total in USD before tax
```

**Sample rows** — 2-3 example rows help the LLM understand data patterns:

```text
| order_id | customer_id | order_date | total_amount | status    |
|----------|-------------|------------|--------------|-----------|
| 1001     | 42          | 2024-01-15 | 89.99        | shipped   |
```

For large schemas (1000+ tables), you can't fit everything in context. Use **schema linking**: retrieve the most relevant tables and columns based on the user's question before generation.

### Schema Linking and Query Execution

```mermaid
sequenceDiagram
    participant U as User
    participant L as LLM
    participant S as Schema Store
    participant D as Database

    U->>L: Natural language question
    L->>S: Retrieve relevant schemas
    S-->>L: Table definitions
    L->>L: Generate SQL
    L->>D: Execute query
    alt Success
        D-->>L: Result set
        L-->>U: Natural language answer
    else Error
        D-->>L: Error message
        L->>L: Fix SQL
        L->>D: Re-execute
        D-->>L: Result set
        L-->>U: Corrected answer
    end
```

### 2. Query Generation Pipeline

```mermaid
flowchart TD
    Q[User Question] → SR[Schema Retrieval]
    SR →|Relevant tables + columns| SG[SQL Generation]
    SG → SQL[Generated SQL]
    SQL → EX[Execute on DB]
    EX →|Success| RI[Result Interpretation]
    EX →|Error| SC[Self-Correction]
    SC →|Retry with fix| SG
    RI → NL[Natural Language Answer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 3. Self-Correction Loop

When generated SQL fails (syntax error, wrong table, missing join), the system feeds the error back to the LLM:

```python
def generate_with_correction(question: str, schema: str, max_retries: int = 3) -> str:
    prompt = build_prompt(question, schema)
    
    for attempt in range(max_retries):
        sql = llm.generate(prompt)
        
        try:
            result = db.execute(sql)
            return interpret_result(question, result)
        except DatabaseError as e:
            # Feed error back to LLM
            prompt += f"\nThe previous SQL failed with error: {e}\nPlease fix the query."
    
    return "I couldn't generate a valid query for this question."
```

### 4. Handling Large Schemas

With 500+ tables, you can't include the full schema. **Schema linking** retrieves relevant tables:

| Technique | How It Works | Tradeoff |
|-----------|-------------|----------|
| Keyword matching | Match question words to table/column names | Fast, misses synonyms |
| Embedding similarity | Embed question and table descriptions, retrieve top-$k$ | Better recall, may retrieve irrelevant tables |
| Two-stage retrieval | Coarse retrieval → fine-grained column selection | Best accuracy, more latency |
| LLM-based selection | Ask the LLM to pick relevant tables from a summary | High accuracy, adds an LLM call |

### 5. Evaluation Benchmarks

**Spider** — cross-database text-to-SQL benchmark with 200+ databases, 10,000+ questions. Measures both exact match and execution accuracy.

**BIRD** — Big Bench for Large-Scale Database Grounded Text-to-SQL. Emphasizes external knowledge reasoning, dirty data, and large database sizes (up to 100GB).

| Metric | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| Execution Accuracy | Does the output produce the correct result? | Most practical — result matters more than syntax |
| Exact Match | Is the SQL identical to the gold standard? | Strict — misses equivalent valid alternatives |
| Valid SQL Rate | Does the generated SQL execute without errors? | Baseline sanity check |

---

## Code Implementation

### Schema-Aware SQL Generation

```python
from openai import OpenAI

client = OpenAI()

SCHEMA_CONTEXT = """
Tables:
- customers(customer_id INT PK, name VARCHAR, email VARCHAR, signup_date DATE)
- orders(order_id INT PK, customer_id INT FK→customers, order_date DATE, total DECIMAL)
- products(product_id INT PK, name VARCHAR, price DECIMAL, category VARCHAR)
- order_items(item_id INT PK, order_id INT FK→orders, product_id INT FK→products, quantity INT, unit_price DECIMAL)
"""

def text_to_sql(question: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"You are a SQL expert. Given the schema below, generate a SQL query to answer the question. Return only the SQL.\n\nSchema:\n{SCHEMA_CONTEXT}"},
            {"role": "user", "content": question}
        ],
        temperature=0.0
    )
    sql = response.choices[0].message.content.strip()
    
    # Remove markdown code fences if present
    if sql.startswith("```"):
        sql = sql.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    
    return {"question": question, "sql": sql}

# Example
result = text_to_sql("What are the top 5 customers by total order amount?")
print(result["sql"])
# SELECT c.name, SUM(o.total) as total_spent
# FROM customers c JOIN orders o ON c.customer_id = o.customer_id
# GROUP BY c.customer_id, c.name
# ORDER BY total_spent DESC LIMIT 5;
```

---

## Interview Angle

- **"Walk me through designing a text-to-SQL system for a database with 500 tables"** — cover schema representation (DDL + descriptions), schema linking (embedding-based retrieval of relevant tables), SQL generation (few-shot with similar examples), and self-correction (execute → error → retry).
- **"How do you handle schemas too large to fit in context?"** — two-stage retrieval: coarse table selection via embedding similarity, then fine-grained column selection. Cache schema embeddings. Use table/column descriptions, not just names.
- **"What's the difference between Spider and BIRD benchmarks?"** — Spider tests cross-database generalization with clean data. BIRD adds external knowledge reasoning, dirty data, and large database sizes. BIRD is harder and more realistic.
- **"How do you prevent SQL injection in generated queries?"** — parameterize inputs, use read-only database connections, sandbox execution, validate generated SQL against allowed patterns, never execute DDL/DML from text-to-SQL.
- **"How do you handle ambiguous questions?"** — ask clarifying questions ("Do you mean total orders or total revenue?"), show the generated SQL for user confirmation before execution, or return multiple interpretations.
- **"What's the role of few-shot examples in text-to-SQL?"** — example question-SQL pairs dramatically improve accuracy. Retrieve similar examples via embedding similarity, include 3-5 in the prompt. This is the highest-ROI improvement for most systems.
- **"How do you evaluate text-to-SQL beyond exact match?"** — execution accuracy (do the results match?), component-level analysis (correct tables, correct joins, correct filters), and human evaluation for semantic correctness of equivalent queries.

---

## Common Mistakes

- **Ignoring schema linking for large databases.** Dumping 500 table DDLs into the prompt overwhelms the context window and degrades generation quality. Retrieve relevant tables first.
- **No self-correction loop.** Generated SQL often has errors on the first attempt (wrong join, missing GROUP BY). A single retry with the error message fixes most failures.
- **Executing DDL/DML from text-to-SQL.** The system should be read-only. Use database permissions, not prompt instructions, to enforce this.
- **Using execution accuracy as the only metric.** Two different SQL queries can produce the same result. Exact match penalizes valid alternatives; execution accuracy captures correctness.
- **Not handling NULL and edge cases.** LLMs often generate SQL that breaks on NULL values, empty result sets, or date boundary conditions. Include edge case examples in few-shot prompts.
- **Confusing column names with business terms.** The column `total_amount` might be called "revenue" in business context. Column descriptions bridge this gap — don't skip them.

---

## Connections

- **→ [RAG Fundamentals](../rag/rag-fundamentals.md)**: Schema linking uses embedding-based retrieval — the same technique as RAG, applied to table/column descriptions instead of document chunks.
- **→ [Tool Use & Function Calling](../agentic-systems/tool-use.md)**: Text-to-SQL can be implemented as a tool (`execute_sql(query)`) in an agentic system. The LLM decides when to query the database.
- **→ [Knowledge Graph Grounding](knowledge-graph-grounding.md)**: When questions require relationship reasoning (multi-table joins across entity relationships), knowledge graphs may be a better fit than complex SQL.
- **→ [Hybrid Retrieval Architectures](hybrid-retrieval-architectures.md)**: Text-to-SQL is one retrieval source in a hybrid system. The router decides when analytical queries should go to SQL vs. documents.
- **→ [API-as-Retrieval](api-as-retrieval.md)**: Some "database questions" are better served by pre-built API endpoints, especially for common queries that benefit from caching.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "Why is schema linking necessary for text-to-SQL systems with large databases (500+ tables)?",
    "options": [
      "The LLM cannot generate SQL without seeing all tables",
      "Including all table DDLs overwhelms the context window and degrades generation quality",
      "Schema linking is only needed for NoSQL databases",
      "It reduces the number of database joins required"
    ],
    "correct": 1,
    "explanation": "With 500+ tables, the full DDL would consume most of the context window. Schema linking retrieves only the relevant tables and columns for the specific question, keeping the context focused and improving SQL generation accuracy."
  },
  {
    "question": "What is the most practical evaluation metric for text-to-SQL systems?",
    "options": [
      "Exact SQL match against gold standard",
      "Execution accuracy — whether the output produces the correct query result",
      "BLEU score comparing generated SQL tokens to reference",
      "Syntactic validity rate only"
    ],
    "correct": 1,
    "explanation": "Execution accuracy checks whether the generated SQL produces the correct result when run against the database. This captures semantically equivalent queries that differ syntactically from the gold standard. Exact match penalizes valid alternative SQL formulations."
  },
  {
    "question": "How does the self-correction pattern improve text-to-SQL accuracy?",
    "options": [
      "It rewrites the user question to be clearer",
      "It executes the SQL, and if it errors, feeds the error message back to the LLM to generate a fixed query",
      "It generates multiple SQL candidates and picks the most common one",
      "It uses a separate model to validate the SQL before execution"
    ],
    "correct": 1,
    "explanation": "Self-correction executes the generated SQL and, on failure, includes the database error message in the prompt for the next attempt. The LLM uses the error (e.g., &#39;column X does not exist&#39;) to fix the query. This pattern corrects most syntax and schema errors in 1-2 retries."
  },
  {
    "question": "Why should text-to-SQL systems enforce read-only database access?",
    "options": [
      "Read-only queries are faster than write queries",
      "To prevent the LLM from generating and executing destructive DDL/DML statements like DROP or DELETE",
      "Because LLMs cannot generate INSERT or UPDATE statements",
      "Read-only access is required for schema linking to work"
    ],
    "correct": 1,
    "explanation": "Even with careful prompting, an LLM might generate destructive SQL (DROP TABLE, DELETE FROM, etc.). Enforcing read-only access at the database permission level is a hard security boundary — it doesn&#39;t rely on the LLM behaving correctly. This is defense in depth."
  },
  {
    "question": "What is the highest-ROI improvement for most text-to-SQL systems?",
    "options": [
      "Using a larger LLM",
      "Including 3-5 similar question-SQL examples retrieved via embedding similarity",
      "Adding more columns to the schema description",
      "Increasing the self-correction retry count to 10"
    ],
    "correct": 1,
    "explanation": "Few-shot examples retrieved via embedding similarity are consistently the highest-ROI improvement. They show the LLM the expected SQL patterns (join style, aggregation approach, naming conventions) for similar questions, dramatically improving first-attempt accuracy."
  }
]'></div>
<div class="flashcard-deck" data-deck-id="text-to-sql" data-cards='[{"front": "What is text-to-SQL and how does it relate to structured grounding?", "back": "Text-to-SQL converts natural language questions into SQL queries, enabling non-technical users to query databases. It is a form of structured grounding where the retrieval target is a database schema and query construction is the generation task."}, {"front": "What are the main challenges in text-to-SQL?", "back": "Schema complexity (large databases with many tables and columns), ambiguity (the same question can have multiple valid SQL interpretations), value matching (mapping NL entities to DB values), and compositional generalization (novel query patterns)."}, {"front": "How does RAG apply to text-to-SQL systems?", "back": "Relevant schema elements (tables, columns, relationships) and example queries are retrieved from a database catalog to augment the prompt. This helps the LLM understand the schema structure and follow query patterns specific to the database."}, {"front": "What is the DAIL-SQL approach?", "back": "A prompt organization strategy that decomposes text-to-SQL into: schema representation (concise table/column descriptions), example selection (retrieve similar Q-SQL pairs), and generation with intermediate reasoning (step-by-step SQL construction)."}, {"front": "What evaluation metrics are used for text-to-SQL?", "back": "Execution accuracy (does the query produce correct results?), exact set match (does the SQL structure match?), and test-suite accuracy (passes multiple test cases). Execution accuracy is most robust as it tolerates semantically equivalent variations."}, {"front": "How do you handle ambiguous natural language in text-to-SQL?", "back": "Multi-step approaches: first clarify the intent through question decomposition, then generate SQL for each sub-question, and combine. Using few-shot examples with the same ambiguity patterns helps the model learn disambiguation strategies."}]'></div>

