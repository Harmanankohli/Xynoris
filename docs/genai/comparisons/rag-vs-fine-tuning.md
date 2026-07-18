---
title: "RAG vs. Fine-Tuning"
tags:
  - genai
  - comparisons
  - rag
  - fine-tuning
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
  - "company: microsoft"
last_reviewed: 2026-07
---

# RAG vs. Fine-Tuning

## TL;DR

**RAG for knowledge, fine-tuning for behavior.** RAG retrieves external information at inference time — best when knowledge changes frequently, you need source citations, or you want to avoid hallucination. Fine-tuning modifies the model's weights — best when you need a specific output style, domain-specific reasoning, or reduced latency. Many production systems combine both: a fine-tuned model with RAG for knowledge retrieval.

???+ eli5 "🧸 Explain Like I'm 5"
    RAG is like giving a doctor a medical textbook to reference before answering — the knowledge stays in the book, not in the doctor's head, and can be updated. Fine-tuning is like sending the doctor to medical school — the knowledge becomes part of who they are, making them faster and more natural, but updating it requires more schooling. Use RAG when facts change often; use fine-tuning when you want a specific personality or style baked in.

=== "RAG"

    **Cost setup:** Low — index documents
    **Cost per query:** Higher — retrieval + generation
    **Latency:** Higher — retrieval step adds time
    **Knowledge freshness:** Real-time — update index instantly
    **Hallucination risk:** Lower — grounded in retrieved sources
    **Customization depth:** Shallow — context only
    **Data requirements:** Documents to index
    **Time to deploy:** Hours
    **Source citations:** Native — retrieved docs are citations

    **Use when:**
    - Knowledge changes frequently (product docs, policies, news)
    - Source citations required (legal, medical, compliance)
    - Large knowledge base — millions of documents
    - Low setup cost — documents available but few training examples
    - Reducing hallucination — grounding responses in evidence

=== "Fine-Tuning"

    **Cost setup:** High — GPU training
    **Cost per query:** Lower — generation only
    **Latency:** Lower — no retrieval step
    **Knowledge freshness:** Static — needs retraining
    **Hallucination risk:** Higher — model may confabulate
    **Customization depth:** Deep — behavior change
    **Data requirements:** Training examples (Q&A pairs)
    **Time to deploy:** Days to weeks
    **Source citations:** Not possible natively

    **Use when:**
    - Specific output style needed (JSON, specific tone, structured)
    - Domain-specific reasoning (medical diagnosis, legal analysis, code)
    - Latency critical — no time for retrieval
    - Behavior change — model needs to "think" differently

<div class="comparison-table" data-rows='[
  {"Dimension":"Cost setup","RAG":"Low (index documents)","Fine-Tuning":"High (GPU training)","Both":"Highest"},
  {"Dimension":"Cost per query","RAG":"Higher (retrieval + generation)","Fine-Tuning":"Lower (generation only)","Both":"Medium"},
  {"Dimension":"Latency","RAG":"Higher (retrieval step)","Fine-Tuning":"Lower (no retrieval)","Both":"Medium"},
  {"Dimension":"Knowledge freshness","RAG":"Real-time (update index)","Fine-Tuning":"Static (retrain needed)","Both":"Real-time"},
  {"Dimension":"Hallucination risk","RAG":"Lower (grounded in sources)","Fine-Tuning":"Higher (model may confabulate)","Both":"Lowest"},
  {"Dimension":"Customization depth","RAG":"Shallow (context only)","Fine-Tuning":"Deep (behavior change)","Both":"Deepest"},
  {"Dimension":"Data requirements","RAG":"Documents to index","Fine-Tuning":"Training examples (Q&A pairs)","Both":"Both"},
  {"Dimension":"Time to deploy","RAG":"Hours","Fine-Tuning":"Days\u2013weeks","Both":"Weeks"},
  {"Dimension":"Maintenance","RAG":"Update index","Fine-Tuning":"Retrain periodically","Both":"Both"},
  {"Dimension":"Source citations","RAG":"Native (retrieved docs)","Fine-Tuning":"Not possible","Both":"Native"}
]'></div>

```mermaid
quadrantChart
    title RAG vs Fine-Tuning: Cost vs Customization
    x-axis "Low Customization" --> "High Customization"
    y-axis "Low Cost" --> "High Cost"
    quadrant-1 "Fine-Tuning (Deep customization, Higher cost)"
    quadrant-2 "RAG + Fine-Tuning (Best of both)"
    quadrant-3 "RAG (Shallow customization, Lower cost)"
    quadrant-4 "Neither (Low customization, Low cost)"
    "RAG only": [0.25, 0.3]
    "Fine-Tuning only": [0.8, 0.7]
    "RAG + Fine-Tuning": [0.7, 0.5]
```

    **When to combine both:**
    - Customer support: fine-tune for tone + RAG for product knowledge
    - Legal analysis: fine-tune for reasoning + RAG for case law
    - Medical Q&A: fine-tune for clinical reasoning + RAG for latest research
    - Code generation: fine-tune for style + RAG for internal API docs

    **Cost analysis** (10,000 queries/day):

    | Approach | Setup Cost | Monthly Cost | Latency |
    |----------|-----------|-------------|---------|
    | RAG | $500 | $3,000 | 2–5s |
    | Fine-tuned GPT-3.5 | $2,000 | $1,500 | 0.5–1s |
    | Fine-tuned Llama 3 8B | $500 | $800 | 0.3–0.8s |
    | RAG + fine-tuned | $2,500 | $2,000 | 1–3s |

    **Decision flowchart:**

    ```mermaid
    graph TD
        A[Need to customize LLM?] --> B{Knowledge change frequently?}
        B -->|Yes| C[RAG]
        B -->|No| D{Need specific output style?}
        D -->|Yes| E{Also need up-to-date knowledge?}
        D -->|No| F{Need source citations?}
        E -->|Yes| G[Both]
        E -->|No| H[Fine-tuning]
        F -->|Yes| C
        F -->|No| I{Latency critical?}
        I -->|Yes| H
        I -->|No| C

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Simple RAG Pipeline

```python
from openai import OpenAI
import numpy as np

class SimpleRAG:
    def __init__(self, documents: list[str]):
        self.client = OpenAI()
        self.documents = documents
        self.embeddings = self._embed(documents)

    def _embed(self, texts: list[str]) -> np.ndarray:
        response = self.client.embeddings.create(
            input=texts, model="text-embedding-3-small"
        )
        return np.array([e.embedding for e in response.data])

    def retrieve(self, query: str, k: int = 3) -> list[str]:
        query_emb = self._embed([query])[0]
        similarities = np.dot(self.embeddings, query_emb)
        top_k = np.argsort(similarities)[-k:][::-1]
        return [self.documents[i] for i in top_k]

    def answer(self, query: str) -> str:
        context = "\n".join(self.retrieve(query))
        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": f"Answer using this context:\n{context}"},
                {"role": "user", "content": query}
            ]
        )
        return response.choices[0].message.content
```

### Fine-Tuning Preparation

```python
import json

def prepare_fine_tuning_data(qa_pairs: list[dict]) -> str:
    """Convert Q&A pairs to OpenAI fine-tuning format."""
    examples = []
    for pair in qa_pairs:
        examples.append(json.dumps({
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": pair["question"]},
                {"role": "assistant", "content": pair["answer"]}
            ]
        }))
    return "\n".join(examples)

# Example
data = [
    {"question": "What is RAG?", "answer": "RAG retrieves external documents..."},
    {"question": "When to fine-tune?", "answer": "Fine-tune when you need..."},
]
print(prepare_fine_tuning_data(data))
```

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Using RAG when you need behavior change. RAG adds knowledge but doesn't change how the model reasons or formats output.
    - **Mistake:** Fine-tuning when knowledge changes daily. Fine-tuned models have static knowledge — retraining is expensive.
    - **Mistake:** Ignoring retrieval quality. A RAG system is only as good as its retrieval — bad retrieval means bad answers.
    - **Mistake:** Not evaluating both approaches. Always benchmark RAG vs. fine-tuning on your specific task before deciding.
    - **Mistake:** Combining both without clear rationale. Adding RAG to a fine-tuned model adds latency and cost — only do it when you need both behavior AND knowledge.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Clear mental model: RAG for knowledge, fine-tuning for behavior
    - Decision framework: what questions to ask to choose between them
    - Cost awareness: setup cost, per-query cost, maintenance burden
    - Real-world experience: you've built one or both
    - Nuance: when to combine both, emerging alternatives

**Common question phrasings:**

- "Your company wants to build a customer support chatbot that answers questions about your product docs. Would you use RAG or fine-tuning?"
- "When would you fine-tune a model instead of using RAG?"
- "How would you reduce hallucination in a RAG system?"
- "What are the trade-offs between RAG and long-context models?"

## Connections

- **Related:** [RAG Fundamentals](../rag/rag-fundamentals.md) — how RAG works
- **Related:** [Fine-Tuning Overview](../../nlp/fine-tuning/full-fine-tuning.md) — how fine-tuning works
- **Related:** [LoRA/PEFT](../../nlp/fine-tuning/lora-peft.md) — parameter-efficient fine-tuning
- **Related:** [Production Patterns](../production-patterns/index.md) — production considerations
- **Related:** [Cache-Augmented Generation](../rag/cache-augmented-generation.md) — a new comparison axis: RAG vs. CAG, where long-context models replace retrieval entirely
- **Next:** [Open vs. Closed Models](open-vs-closed-models.md) — another key decision

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "When should you choose RAG over fine-tuning?",
    "options": [
      "When you need a specific output format",
      "When knowledge changes frequently and you need source citations",
      "When latency is the top priority",
      "When you have millions of training examples"
    ],
    "correct": 1,
    "explanation": "RAG is best when knowledge is dynamic (update the index), you need citations (retrieved docs are the source), and you want to reduce hallucination (grounded in evidence)."
  },
  {
    "question": "What is the main advantage of fine-tuning over RAG?",
    "options": [
      "Lower setup cost",
      "Deeper customization of model behavior and output style",
      "Better source citations",
      "Real-time knowledge updates"
    ],
    "correct": 1,
    "explanation": "Fine-tuning changes the model&#39;s weights, enabling deep changes in behavior, reasoning patterns, and output format — not just adding context."
  },
  {
    "question": "When would you combine RAG and fine-tuning?",
    "options": [
      "Never — they are mutually exclusive",
      "When you need specific output style AND up-to-date knowledge",
      "Only when you have unlimited budget",
      "Only for research purposes"
    ],
    "correct": 1,
    "explanation": "Combining both is common in production: fine-tune for tone/format/reasoning, use RAG for dynamic knowledge retrieval."
  },
  {
    "question": "What is the main risk of fine-tuning without RAG?",
    "options": [
      "Higher latency",
      "Knowledge becomes stale and model may hallucinate without grounding",
      "Lower accuracy on training data",
      "Increased cost"
    ],
    "correct": 1,
    "explanation": "Fine-tuned models have static knowledge (cutoff date) and may confabulate answers without retrieved evidence to ground them."
  },
  {
    "question": "Which emerging alternative reduces the need for RAG?",
    "options": [
      "Smaller models",
      "Long-context models (e.g., Gemini 1M context) that can fit entire knowledge bases",
      "Faster GPUs",
      "Simpler prompts"
    ],
    "correct": 1,
    "explanation": "Long-context models can process entire document collections in a single prompt, reducing the need for separate retrieval — though cost and latency trade-offs remain."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="rag-vs-fine-tuning" data-cards='[
  {"front": "What is the rule of thumb for choosing RAG versus fine-tuning?", "back": "RAG for knowledge, fine-tuning for behavior. RAG retrieves external information at inference time. Fine-tuning modifies the model weights to change behavior and output style."},
  {"front": "When should you use RAG over fine-tuning?", "back": "When knowledge changes frequently, you need source citations, you have a large knowledge base, or you want to reduce hallucination by grounding responses in retrieved evidence."},
  {"front": "When should you use fine-tuning over RAG?", "back": "When you need a specific output style, domain-specific reasoning, latency is critical, or you need deep behavior changes in how the model thinks and formats responses."},
  {"front": "When should you combine both RAG and fine-tuning?", "back": "When you need both behavior customization and up-to-date knowledge. Examples: fine-tuned customer support agent with RAG for product docs, or fine-tuned legal model with RAG for case law."},
  {"front": "What is the main risk of fine-tuning without RAG?", "back": "Knowledge becomes stale and the model may hallucinate without retrieved evidence to ground responses. Fine-tuned models have a static knowledge cutoff date."},
  {"front": "What emerging alternative reduces the need for RAG?", "back": "Long-context models with million-token context windows that can fit entire knowledge bases in a single prompt, though cost and latency trade-offs remain."},
  {"front": "What is the cost crossover consideration between approaches?", "back": "RAG has lower setup cost but higher per-query cost due to retrieval. Fine-tuning has higher setup cost but lower per-query cost. Many production systems find the combined approach optimal."}
]'></div>
