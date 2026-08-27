---
title: Chunking Strategies
tags:
  - genai
  - rag
  - chunking
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Chunking Strategies

## TL;DR

Chunking directly controls retrieval quality. Split too large and you introduce noise; split too small and you lose context. The main approaches — fixed-size, recursive character, semantic, and document-structure-based — each make different trade-offs. Overlap between chunks is critical — without it, answers that span boundaries get lost.

## Intuition

Think of chunking like highlighting a textbook for an open-book exam. If you highlight entire chapters, you'll carry too much irrelevant material. If you highlight individual words, you lose the surrounding context that gives them meaning. The sweet spot is highlighting **self-contained passages** — a paragraph, a section, a theorem with its proof. Overlap is like re-highlighting the last sentence of one passage at the start of the next, so you never sever a thought mid-sentence.

## How It Works

### Fixed-Size Chunking

The simplest approach: split every $N$ characters (or tokens), with a stride of $S$ characters for overlap.

- **Chunk size**: 512-1024 tokens is common for most embedding models.
- **Overlap**: 10-20% of chunk size (e.g., 50-100 tokens for 512-token chunks).
- **Pros**: Simple, predictable, fast.
- **Cons**: Breaks mid-sentence, ignores document structure.

### Recursive Character Chunking

Splits on a hierarchy of separators: paragraphs (`\n\n`) → sentences (`. `) → words (` `) → characters. Tries the largest separator first; only falls back to smaller ones when a chunk exceeds the size limit.

- **Pros**: Respects natural text boundaries.
- **Cons**: Chunk sizes still vary; doesn't understand semantic units.
- **LangChain default**: `RecursiveCharacterTextSplitter` with `chunk_size=1000`, `chunk_overlap=200`.

### Semantic Chunking

Embeds each sentence, computes cosine similarity between consecutive sentences, and splits where similarity drops below a threshold. The intuition: if two adjacent sentences are semantically dissimilar, there's a topic boundary.

- **Pros**: Chunks are semantically coherent.
- **Cons**: Requires an embedding model pass during indexing (expensive). Threshold tuning is corpus-dependent.
- **Threshold**: Typically 0.7-0.85 cosine similarity.

### Document-Structure-Based Chunking

Uses the document's own structure — headings, sections, lists, tables — to define chunk boundaries. A section becomes a chunk; if it's too long, fall back to recursive splitting within it.

- **Pros**: Preserves document semantics (a "Methods" section stays together).
- **Cons**: Requires structured input (Markdown, HTML, DOCX). Doesn't work for plain text.

### Agentic / LLM-Based Chunking

Use an LLM to identify logical breakpoints and summarize each chunk. Expensive but highest quality for complex documents (legal contracts, research papers with nested references).

### Key Tradeoffs

| Strategy | Quality | Cost | Latency | Best For |
|----------|---------|------|---------|----------|
| Fixed-size | Low | Low | Low | Prototyping, homogeneous text |
| Recursive char | Medium | Low | Low | General-purpose, LangChain default |
| Semantic | High | Medium | Medium | Topic-diverse documents |
| Structure-based | High | Low | Low | Structured docs (HTML, Markdown) |
| Agentic | Highest | High | High | Complex, high-value documents |

## Key Equations

**Overlap ratio**:

$$\text{overlap ratio} = \frac{\text{overlap tokens}}{\text{chunk size tokens}}$$


A ratio of 0.1-0.2 is standard.

**Number of chunks for a document**:

$$n = \left\lceil \frac{L - \text{chunk size}}{\text{chunk size} - \text{overlap}} \right\rceil + 1$$


where $L$ is the document length in tokens.

**Semantic chunking boundary score** between sentences $s_i$ and $s_{i+1}$:

$$\text{boundary}(s_i) = 1 - \cos(\mathbf{e}(s_i), \mathbf{e}(s_{i+1}))$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


Split when $\text{boundary}(s_i) > \tau$ (threshold).

???+ eli5 "🧸 Explain Like I'm 5"
    Chunk size tradeoffs with real numbers. 1000-token doc. **(1) Fixed 200-token chunks**: 5 chunks, 50-token overlap. Chunk 1: tokens 1-200, Chunk 2: 151-350 (overlaps 151-200). Retriever pulls Chunk 2, but answer spans tokens 195-210 → 15 tokens in Chunk 1, 15 in Chunk 2 → split answer! Overlap saves it. **(2) Single-sentence chunks**: 40 sentences, avg 25 tokens each. Retriever gets sentence 14: "The rate was 3.2%." Missing context from sentence 13: "In Q4 2023, unemployment..." → incomplete. **(3) Semantic chunking**: Compute embeddings e(s₁), e(s₂), ..., e(s₄₀). Boundary score: 1 - cos(e(s₁₃), e(s₁₄)) = 0.15 (topic shift from unemployment to inflation).
**Context preservation metric** (for evaluating chunk quality):

$$\text{CP} = \frac{|\{\text{chunks where the answer is fully contained}\}|}{|\{\text{chunks containing part of the answer}\}|}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


The context preservation metric measures how well chunks capture complete answers.

## Code Implementation

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

# --- Fixed-size / Recursive Character Chunking ---
def recursive_chunk(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)

# --- Semantic Chunking ---
def semantic_chunk(
    text: str,
    model_name: str = "all-MiniLM-L6-v2",
    threshold: float = 0.75,
) -> list[str]:
    # Split into sentences first
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(sentences)

    chunks, current_chunk = [], [sentences[0]]
    for i in range(1, len(sentences)):
        sim = np.dot(embeddings[i - 1], embeddings[i]) / (
            np.linalg.norm(embeddings[i - 1]) * np.linalg.norm(embeddings[i])
        )
        if sim < threshold:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = [sentences[i]]
        else:
            current_chunk.append(sentences[i])

    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")

    return chunks

# --- Structure-based (Markdown) ---
def markdown_chunk(text: str, max_size: int = 1024) -> list[str]:
    """Split on Markdown headings, then size-limit each section."""
    import re
    sections = re.split(r"(?m)(?=^#{1,3} )", text)
    chunks = []
    for section in sections:
        if len(section) <= max_size:
            chunks.append(section.strip())
        else:
            # Fall back to recursive for oversized sections
            chunks.extend(recursive_chunk(section, chunk_size=max_size))
    return [c for c in chunks if c]
```

## Interview Angle

- **"How would you chunk documents for a RAG system?"** — Start with recursive character as baseline, then discuss why you'd upgrade (semantic for topic-diverse corpuses, structure-based for Markdown/HTML). Mention overlap.
- **"What chunk size should I use?"** — Match to your embedding model's max input (e.g., 512 for `all-MiniLM-L6-v2`, 8192 for `text-embedding-3-large`). Smaller chunks = higher recall, lower precision. Larger = more context per chunk but noisier retrieval.
- **"How do you evaluate chunking quality?"** — Measure retrieval recall (does the right chunk get retrieved?) and context preservation (is the full answer contained in the retrieved chunk?).

## Common Follow-Up Questions

1. How does chunk size interact with embedding model max token length?
2. How do you handle tables, images, and code blocks during chunking?
3. What's the tradeoff between chunk count and retrieval latency?
4. How do you handle documents with cross-references (e.g., "see Section 3.2")?
5. Would you chunk differently for extractive vs. generative QA?

## Common Mistakes

- **No overlap.** Without overlap, the answer to a question that spans a chunk boundary will be split across two chunks, and retrieval will only return one.
- **Chunk size too large.** Embedding models truncate long inputs, silently discarding content. A 4096-token chunk into a 512-token model loses 87.5% of the text.
- **Ignoring document structure.** Splitting a table mid-row or a code block mid-function produces garbage chunks.
- **Not chunking metadata.** Store the source document ID, page number, and section heading with each chunk for citation.
- **One-size-fits-all.** Different document types (FAQ vs. legal contract vs. code) need different strategies.

## System Design Angle

Chunking decisions surface in system design interviews when discussing the **ingestion pipeline**. Key points:

- **Pipeline architecture**: Document upload → format detection → parsing (PDF, DOCX, HTML) → chunking → embedding → indexing. Each stage should be independently scalable.
- **Chunking as a configurable parameter**: Store chunk size and overlap in a config, not hardcoded. Different document types may need different settings. A/B test chunking strategies on retrieval quality.
- **Cost analysis**: For a corpus of $N$ documents averaging $T$ tokens each, with chunk size $C$ and overlap $O$, you generate $\approx \frac{NT}{C-O}$ chunks. Each chunk costs one embedding API call. Semantic chunking adds $N$ embedding calls per document for sentence-level embeddings.
- **Re-chunking strategy**: When you change chunking parameters, you need to re-index the entire corpus. Design the pipeline so re-chunking doesn't require re-parsing (cache parsed documents).
- **Hybrid approach**: Use structure-based chunking for well-formed docs (Markdown, HTML) and recursive character for plain text. Route through a format classifier.

## Walkthrough

???+ example "Step 1: Chunk Size Tradeoffs — Precision vs. Context"
    Chunk size directly controls retrieval quality. Too large (2000+ tokens) and each chunk contains noise that dilutes relevance signals — the embedding vector averages over irrelevant content. Too small (under 100 tokens) and chunks lose the context needed to answer questions. The sweet spot is 256–1024 tokens for most embedding models. Match chunk size to the embedding model's max input length: `all-MiniLM-L6-v2` caps at 256 tokens; `text-embedding-3-large` handles 8191. Smaller chunks give higher recall (more chances to match), larger chunks give higher precision per result.

??? example "Step 2: Fixed-Size & Recursive Character Chunking"
    Fixed-size chunking splits every N tokens with a stride of S tokens for overlap. Simple and fast, but breaks mid-sentence and ignores document structure. Recursive character chunking improves on this by trying separators in order: paragraph breaks (`\n\n`) → sentences (`. `) → words (` `) → characters. It respects natural text boundaries while maintaining a target chunk size. This is the LangChain `RecursiveCharacterTextSplitter` default — use it as your baseline before considering more expensive strategies. Set overlap to 10–20% of chunk size to prevent boundary splits.

??? example "Step 3: Semantic Chunking — Topic-Aware Splits"
    Semantic chunking embeds each sentence, computes cosine similarity between consecutive sentences, and creates a split where similarity drops below a threshold (typically 0.7–0.85). This naturally identifies topic boundaries — when the content shifts from "unemployment rates" to "inflation trends," the embedding similarity drops. The result is variable-length chunks that respect semantic coherence. The cost: one embedding model pass across all sentences during indexing. Use this for topic-diverse documents where a single paragraph boundary may not align with topic shifts.

??? example "Step 4: Structure-Based & Agentic Chunking"
    Structure-based chunking uses the document's own headings, sections, and lists to define boundaries — a Markdown section becomes a chunk, with recursive fallback for oversized sections. This preserves document semantics and works well for HTML, Markdown, and formatted PDFs. Agentic/LLM-based chunking uses an LLM to identify logical breakpoints and optionally summarize each chunk. It produces the highest quality chunks for complex documents (legal contracts, research papers) but is expensive and slow. Reserve agentic chunking for high-value document collections where chunk quality is critical.

??? example "Step 5: Evaluating & Choosing a Strategy"
    Measure chunk quality with two metrics: retrieval recall (does the right chunk get retrieved?) and context preservation (is the full answer contained in a single chunk?). Run an A/B test on a sample of queries: index the same document set with two chunking strategies, then compare retrieval metrics. The shape of your documents determines the best strategy: recursive character for plain text, structure-based for Markdown/HTML, semantic for topic-diverse corpora, and agentic for complex high-value documents. Don't forget metadata — store source, section heading, and page number with each chunk for citation.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Chunking is the first step of the indexing pipeline.
- **→ [Embedding Models](embedding-models.md)**: Chunk size must respect the embedding model's max input length.
- **→ [Retrieval Strategies](retrieval-strategies.md)**: Chunk granularity affects whether dense or sparse retrieval works better.
- **→ [Reranking](reranking.md)**: Reranking partially compensates for imperfect chunking by re-scoring retrieved results.
- **→ [Advanced RAG](advanced-rag.md)**: Parent-child chunking and late chunking are advanced strategies that build on these fundamentals.
- **→ [Domain-Specific RAG](domain-specific-rag.md)**: Domain-aware chunking — by legal section, clinical note section, or AST for code — adapts chunking to document structure.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is overlap between chunks important?", "options": ["It increases the total number of chunks for better recall", "It prevents answers that span chunk boundaries from being lost", "It reduces the embedding cost per chunk", "It makes chunks more uniform in size"], "correct": 1, "explanation": "Without overlap, a sentence or answer that straddles a chunk boundary gets split across two chunks. Retrieval will typically return only one chunk, so the answer is incomplete. Overlap (typically 10-20% of chunk size) ensures boundary content appears in adjacent chunks."}, {"question": "How does semantic chunking determine where to split a document?", "options": ["It splits at fixed character intervals", "It uses document headings and section markers", "It computes cosine similarity between consecutive sentences and splits where similarity drops below a threshold", "It uses an LLM to identify logical breakpoints in every document"], "correct": 2, "explanation": "Semantic chunking embeds each sentence, computes cosine similarity between consecutive pairs, and creates a split where the similarity drops below a threshold (typically 0.7-0.85). This naturally identifies topic boundaries where the content shifts semantically."}, {"question": "What happens if you feed a 4096-token chunk into an embedding model with a 512-token max input?", "options": ["The model automatically summarizes the chunk before embedding", "The model raises an error and rejects the chunk", "The model silently truncates, losing 87.5% of the content", "The model splits the chunk internally and averages the embeddings"], "correct": 2, "explanation": "Most embedding models silently truncate inputs that exceed their max token length. A 4096-token chunk into a 512-token model loses the vast majority of the text. This is why chunk size must be matched to the embedding model&#39;s max input length."}, {"question": "Which chunking strategy is the LangChain default?", "options": ["Fixed-size chunking with 512 tokens", "Semantic chunking with cosine similarity threshold", "Recursive character text splitting with chunk_size=1000 and chunk_overlap=200", "Document-structure-based chunking on Markdown headings"], "correct": 2, "explanation": "LangChain&#39;s default splitter is RecursiveCharacterTextSplitter with chunk_size=1000 and chunk_overlap=200. It tries splitting on paragraph breaks first, then sentences, then words, then characters, respecting natural text boundaries while maintaining size limits."}, {"question": "What is the main tradeoff when choosing chunk size?", "options": ["Larger chunks cost more to store but are faster to retrieve", "Smaller chunks improve precision but reduce the context available per chunk for answer generation", "Larger chunks always produce better retrieval recall", "Chunk size has no impact on retrieval quality, only on storage cost"], "correct": 1, "explanation": "Smaller chunks provide more precise retrieval (higher recall for specific facts) but each chunk contains less context, which can hurt generation quality. Larger chunks provide more context but introduce noise. The sweet spot depends on the embedding model and use case, typically 512-1024 tokens."}]'></div>
<div class="flashcard-deck" data-deck-id="chunking-strategies" data-cards='[{"front": "What are the main chunking strategies for RAG?", "back": "Fixed-size (split every N tokens with overlap), recursive character (split on natural boundaries recursively), semantic (split by meaning using embeddings), and document-structure-based (split by headers, paragraphs, sections)."}, {"front": "Why is overlap between chunks critical?", "back": "Without overlap, answers that span chunk boundaries get lost. A sentence or idea that starts at the end of one chunk and continues into the next is severed, causing incomplete retrieval. Typical overlap is 10-20% of chunk size."}, {"front": "What is semantic chunking and when should you use it?", "back": "Splitting documents at semantic boundaries using embedding similarity. When the similarity between consecutive sentences drops below a threshold, a new chunk starts. Best for content-rich documents with clear topic transitions."}, {"front": "What chunk size works best for most embedding models?", "back": "512-1024 tokens is common. Smaller chunks (128-256) increase retrieval specificity but lose context. Larger chunks (2048+) provide more context but introduce noise. The optimal size depends on the embedding model context window."}, {"front": "How does document-structure-aware chunking work?", "back": "Uses document structure (headers, paragraphs, sections, list items) as natural chunk boundaries. Markdown headers, HTML tags, or PDF structure are parsed to create semantically coherent chunks that respect the original document organization."}, {"front": "What is agentic chunking?", "back": "Using an LLM to intelligently split documents by understanding content. The LLM identifies topic boundaries, extracts key information, and creates self-contained chunks. More expensive but produces higher-quality chunks for complex documents."}]'></div>


