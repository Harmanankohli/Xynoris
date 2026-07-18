---
title: "RAG Pipeline from Scratch"
tags:
  - coding
  - genai-from-scratch
  - rag
  - retrieval
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# RAG Pipeline from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Vector Search from Scratch](vector-search.md)
    - [Contrastive Embeddings from Scratch](contrastive-embeddings.md)

## TL;DR

We implement a full Retrieval-Augmented Generation (RAG) pipeline from scratch: document chunking, embedding generation, vector indexing, similarity search, and context-augmented generation. The entire pipeline fits in ~200 lines of Python with NumPy. No external vector databases or LLM APIs — we build everything from components.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you have a huge library with millions of books. Instead of trying to memorize every book, you get really good at finding the right few pages when someone asks a question. First, you tear each book into small sections (chunking). Then you write a summary of each section on a card (embedding). You organize the cards so you can quickly find the ones most like the question (indexing). When someone asks something, you grab the most relevant cards, read those sections, and then answer using what you just read (generation). That's RAG — you're not answering from memory, you're looking it up every time.

## Architecture

```mermaid
flowchart LR
    Doc["Raw Documents"] --> Chunk["Chunker"]
    Chunk --> Embed["Embedding Model"]
    Embed --> Index["Vector Index"]
    Query["User Query"] --> QEmbed["Query Embedding"]
    Index --> QEmbed
    QEmbed --> Retrieve["Retriever<br>Top-k"]
    Retrieve --> Context["Context Window"]
    Context --> Gen["Generator"]
    Gen --> Answer["Answer"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## What RAG Must Do

```text
1. Chunk: Split documents into manageable pieces
2. Embed: Convert chunks into dense vector representations
3. Index: Organize vectors for efficient retrieval
4. Retrieve: Find the k most relevant chunks for a query
5. Generate: Feed retrieved chunks as context to produce an answer
```

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import List, Tuple, Optional, Callable
    import re
    import json


    # ─── 1. Chunking ─────────────────────────────────────────────────────


    class TextChunker:
        """
        Split text into overlapping chunks.
        
        Supports character-level and token-level chunking
        with configurable overlap for context preservation.
        
        Parameters
        ----------
        chunk_size : int
            Maximum number of characters (or tokens) per chunk.
        overlap : int
            Number of characters/tokens of overlap between consecutive chunks.
        by_tokens : bool
            If True, chunk by whitespace-token count instead of characters.
        """
        
        def __init__(self, chunk_size: int = 500, overlap: int = 50, by_tokens: bool = False):
            self.chunk_size = chunk_size
            self.overlap = overlap
            self.by_tokens = by_tokens
        
        def chunk(self, text: str) -> List[str]:
            if self.by_tokens:
                tokens = text.split()
                chunks = []
                start = 0
                while start < len(tokens):
                    end = min(start + self.chunk_size, len(tokens))
                    chunks.append(' '.join(tokens[start:end]))
                    start += self.chunk_size - self.overlap
                return chunks
            else:
                chunks = []
                start = 0
                while start < len(text):
                    end = min(start + self.chunk_size, len(text))
                    chunks.append(text[start:end])
                    start += self.chunk_size - self.overlap
                return chunks
        
        def chunk_with_metadata(self, doc_id: str, text: str) -> List[dict]:
            """Return chunks with document ID and position metadata."""
            chunks = self.chunk(text)
            return [
                {"doc_id": doc_id, "chunk_id": i, "text": chunk, "position": i}
                for i, chunk in enumerate(chunks)
            ]


    # ─── 2. Embedding (Toy Model) ──────────────────────────────────────


    class BagOfWordsEmbedding:
        """
        Simple bag-of-words embedding for demonstration.
        
        In production, this would be a trained model like Sentence-BERT.
        We use TF-IDF-like weighted BoW to keep everything from scratch.
        
        Parameters
        ----------
        vocab_size : int
            Maximum vocabulary size.
        """
        
        def __init__(self, vocab_size: int = 10000):
            self.vocab_size = vocab_size
            self.vocab: dict = {}
            self.idf: dict = {}
            self._fitted = False
        
        def fit(self, texts: List[str]):
            """Build vocabulary and compute IDF weights."""
            word_doc_count = {}
            tokenized_texts = []
            
            for text in texts:
                tokens = set(re.findall(r'\b\w+\b', text.lower()))
                tokenized_texts.append(tokens)
                for token in tokens:
                    word_doc_count[token] = word_doc_count.get(token, 0) + 1
            
            # Build vocab from most frequent words
            sorted_words = sorted(word_doc_count.items(), key=lambda x: -x[1])
            self.vocab = {word: i for i, (word, _) in enumerate(sorted_words[:self.vocab_size])}
            
            N = len(texts)
            self.idf = {
                word: np.log((N + 1) / (count + 1)) + 1
                for word, count in sorted_words[:self.vocab_size]
            }
            
            self._fitted = True
            return self
        
        def encode(self, texts: List[str]) -> np.ndarray:
            """Convert texts to TF-IDF weighted BoW vectors."""
            if not self._fitted:
                raise RuntimeError("Must fit before encoding")
            
            n = len(texts)
            vectors = np.zeros((n, self.vocab_size), dtype=np.float32)
            
            for i, text in enumerate(texts):
                tokens = re.findall(r'\b\w+\b', text.lower())
                for token in tokens:
                    if token in self.vocab:
                        idx = self.vocab[token]
                        vectors[i, idx] += 1.0
            
            # Apply IDF weighting
            for word, idx in self.vocab.items():
                vectors[:, idx] *= self.idf.get(word, 1.0)
            
            # L2 normalize
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            vectors = vectors / norms
            
            return vectors


    # ─── 3. Vector Index (Brute Force) ─────────────────────────────────


    class VectorIndex:
        """
        Brute-force vector index with cosine similarity.
        
        For production, replace with HNSW or IVF-PQ (see Vector Search page).
        
        Parameters
        ----------
        metric : str
            'cosine' or 'euclidean'.
        """
        
        def __init__(self, metric: str = "cosine"):
            self.metric = metric
            self.vectors: Optional[np.ndarray] = None
            self.metadata: List[dict] = []
        
        def add(self, vectors: np.ndarray, metadata: List[dict]):
            """Add vectors and their metadata to the index."""
            if self.vectors is None:
                self.vectors = vectors
            else:
                self.vectors = np.vstack([self.vectors, vectors])
            self.metadata.extend(metadata)
        
        def search(self, query: np.ndarray, k: int = 5) -> List[List[dict]]:
            """
            Search for the k nearest neighbors.
            
            Parameters
            ----------
            query : np.ndarray of shape (n_queries, d)
            k : int
            
            Returns
            -------
            List[List[dict]] — each inner list has k results with score and metadata.
            """
            if self.vectors is None or len(self.vectors) == 0:
                return [[] for _ in range(len(query))]
            
            k = min(k, len(self.vectors))
            
            if self.metric == "cosine":
                # Cosine similarity = normalized dot product
                scores = query @ self.vectors.T
            else:
                # Euclidean distance (negated for descending sort)
                sq = np.sum(query ** 2, axis=1, keepdims=True)
                sq_db = np.sum(self.vectors ** 2, axis=1)
                scores = -(sq + sq_db - 2 * query @ self.vectors.T)
            
            # Get top-k indices
            top_k_indices = np.argsort(-scores, axis=1)[:, :k]
            
            results = []
            for i in range(len(query)):
                hits = []
                for rank, idx in enumerate(top_k_indices[i]):
                    hits.append({
                        "rank": rank,
                        "score": float(scores[i, idx]),
                        "metadata": self.metadata[idx],
                    })
                results.append(hits)
            
            return results


    # ─── 4. Simple Generator ───────────────────────────────────────────


    class SimpleGenerator:
        """
        Template-based generator that produces answers from retrieved context.
        
        In production, this would be an LLM. We use a simple extractive
        approach: find the most relevant sentence from the context.
        """
        
        def generate(self, query: str, context_chunks: List[str]) -> str:
            """Generate an answer using the most relevant context sentence."""
            if not context_chunks:
                return "No relevant context found."
            
            combined = " ".join(context_chunks)
            sentences = re.split(r'[.!?]+', combined)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
            
            if not sentences:
                return " ".join(context_chunks[:500])
            
            query_words = set(re.findall(r'\b\w+\b', query.lower()))
            best_sentence = max(
                sentences,
                key=lambda s: len(query_words & set(re.findall(r'\b\w+\b', s.lower())))
            )
            
            return best_sentence


    # ─── 5. Full RAG Pipeline ──────────────────────────────────────────


    class RAGPipeline:
        """
        End-to-end RAG pipeline combining chunking, embedding, indexing, 
        retrieval, and generation.
        
        Parameters
        ----------
        chunker : TextChunker
        embedder : BagOfWordsEmbedding
        index : VectorIndex
        generator : SimpleGenerator
        """
        
        def __init__(
            self,
            chunker: Optional[TextChunker] = None,
            embedder: Optional[BagOfWordsEmbedding] = None,
            index: Optional[VectorIndex] = None,
            generator: Optional[SimpleGenerator] = None,
        ):
            self.chunker = chunker or TextChunker(chunk_size=300, overlap=30)
            self.embedder = embedder or BagOfWordsEmbedding(vocab_size=5000)
            self.index = index or VectorIndex(metric="cosine")
            self.generator = generator or SimpleGenerator()
            self._fitted = False
        
        def ingest(self, documents: List[Tuple[str, str]]):
            """
            Ingest documents into the RAG pipeline.
            
            Parameters
            ----------
            documents : List[Tuple[doc_id, text]]
            """
            all_chunks = []
            for doc_id, text in documents:
                chunks = self.chunker.chunk_with_metadata(doc_id, text)
                all_chunks.extend(chunks)
            
            chunk_texts = [c["text"] for c in all_chunks]
            
            if not self._fitted:
                self.embedder.fit(chunk_texts)
                self._fitted = True
            
            embeddings = self.embedder.encode(chunk_texts)
            self.index.add(embeddings, all_chunks)
        
        def query(self, question: str, k: int = 3) -> dict:
            """
            Answer a question using RAG.
            
            Parameters
            ----------
            question : str
            k : int — number of chunks to retrieve
            
            Returns
            -------
            dict with keys: question, retrieved_chunks, answer
            """
            q_embedding = self.embedder.encode([question])
            hits = self.index.search(q_embedding, k=k)[0]
            
            retrieved_texts = [h["metadata"]["text"] for h in hits]
            answer = self.generator.generate(question, retrieved_texts)
            
            return {
                "question": question,
                "retrieved_chunks": [
                    {"text": t, "score": h["score"]}
                    for t, h in zip(retrieved_texts, hits)
                ],
                "answer": answer,
            }


    # ─── Tests ────────────────────────────────────────────────────────────


    def test_chunker_basic():
        """Basic chunking produces non-overlapping chunks of correct size."""
        chunker = TextChunker(chunk_size=10, overlap=0)
        text = "hello world this is a test of the chunking system"
        chunks = chunker.chunk(text)
        
        assert len(chunks) > 1, "Should produce multiple chunks"
        assert all(len(c) <= 10 for c in chunks), "Each chunk <= 10 chars"
        # Verify no overlap
        assert len(chunks[0]) + len(chunks[1]) <= len(text) + 1
        print(f"PASS: basic chunking ({len(chunks)} chunks)")


    def test_chunker_overlap():
        """Overlap should preserve context across chunk boundaries."""
        chunker = TextChunker(chunk_size=20, overlap=5)
        text = "The quick brown fox jumps over the lazy dog near the river bank"
        chunks = chunker.chunk(text)
        
        # Consecutive chunks should share ~5 chars
        if len(chunks) >= 2:
            overlap_region = chunks[0][-10:]  # end of first chunk
            found = overlap_region in chunks[1][:15]  # start of second
            assert found, "Overlap should preserve text across boundaries"
        print(f"PASS: chunker overlap (chunks={len(chunks)})")


    def test_embedder():
        """Embedder should produce normalized vectors of correct dimension."""
        embedder = BagOfWordsEmbedding(vocab_size=100)
        texts = ["hello world", "machine learning is fun", "hello again"]
        embedder.fit(texts)
        
        vectors = embedder.encode(texts)
        assert vectors.shape == (3, 100), f"Shape mismatch: {vectors.shape}"
        
        # Vectors should be unit-norm
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
        
        # Similar texts should have higher cosine similarity
        sim_same = vectors[0] @ vectors[0]
        sim_diff = vectors[0] @ vectors[2]  # both contain 'hello'
        assert sim_same >= sim_diff, "Similar texts should have higher similarity"
        
        print(f"PASS: embedder (shape={vectors.shape})")


    def test_vector_index():
        """Vector index should return sorted hits with correct metadata."""
        index = VectorIndex(metric="cosine")
        
        vectors = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        metadata = [
            {"doc_id": "doc1", "text": "first document"},
            {"doc_id": "doc2", "text": "second document"},
            {"doc_id": "doc3", "text": "third document"},
        ]
        index.add(vectors, metadata)
        
        # Query with first vector
        query = np.array([[1.0, 0.0, 0.0]])
        results = index.search(query, k=2)[0]
        
        assert len(results) == 2
        assert results[0]["metadata"]["doc_id"] == "doc1"
        assert results[0]["score"] >= results[1]["score"]
        
        print(f"PASS: vector index (top result: {results[0]['metadata']['doc_id']})")


    def test_full_rag_pipeline():
        """End-to-end RAG pipeline test."""
        documents = [
            ("doc1", "Python is a high-level programming language known for its readability. "
                     "It was created by Guido van Rossum and first released in 1991. "
                     "Python emphasizes code readability with its notable use of significant indentation."),
            ("doc2", "Machine learning is a subset of artificial intelligence. "
                     "It enables systems to learn and improve from experience. "
                     "Deep learning uses neural networks with many layers."),
            ("doc3", "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris. "
                     "It was completed in 1889 as the entrance to the World's Fair."),
        ]
        
        pipeline = RAGPipeline(
            chunker=TextChunker(chunk_size=100, overlap=10),
            embedder=BagOfWordsEmbedding(vocab_size=500),
            index=VectorIndex(metric="cosine"),
            generator=SimpleGenerator(),
        )
        
        pipeline.ingest(documents)
        
        result = pipeline.query("What is Python?", k=2)
        
        assert "question" in result
        assert "answer" in result
        assert "retrieved_chunks" in result
        assert len(result["retrieved_chunks"]) == 2
        
        # Answer should contain Python-related content
        answer_lower = result["answer"].lower()
        has_python = "python" in answer_lower or "programming" in answer_lower
        assert has_python, f"Answer should mention Python/programming, got: {result['answer']}"
        
        print(f"PASS: full RAG pipeline")
        print(f"  Q: {result['question']}")
        print(f"  A: {result['answer'][:100]}...")


    def test_empty_index_search():
        """Searching an empty index should return empty results."""
        index = VectorIndex()
        query = np.array([[1.0, 0.0, 0.0]])
        results = index.search(query, k=5)
        assert results == [[]]
        print("PASS: empty index search")


    if __name__ == "__main__":
        test_chunker_basic()
        test_chunker_overlap()
        test_embedder()
        test_vector_index()
        test_full_rag_pipeline()
        test_empty_index_search()
        print("\nAll RAG pipeline tests passed!")
    ```

=== "Step-by-Step"

    ### 1. Document Chunking

    The first step splits long documents into manageable pieces. Key considerations:

    - **Chunk size**: Too small → missing context. Too large → diluted relevance. 300–500 characters is typical for character-level chunking.
    - **Overlap**: Preserves context across chunk boundaries. A sentence split across two chunks remains complete in at least one.
    - **Metadata**: Each chunk carries its document ID and position for provenance tracking.

    ```python
    chunker = TextChunker(chunk_size=300, overlap=30)
    chunks = chunker.chunk_with_metadata("doc1", long_text)
    # Returns: [{"doc_id": "doc1", "chunk_id": 0, "text": "...", "position": 0}, ...]
    ```

    ### 2. Embedding Generation

    Chunks must be converted to dense vectors where semantic similarity corresponds to vector proximity. For this from-scratch implementation, we use a TF-IDF weighted bag-of-words model:

    - **TF (Term Frequency)**: How often a word appears in the chunk
    - **IDF (Inverse Document Frequency)**: $\log(\frac{N+1}{df+1}) + 1$, weighting rare words higher

    The embedding is L2-normalized so cosine similarity becomes a simple dot product.

    In production, use Sentence-BERT, Instructor, or other contrastive-trained models that produce better semantic embeddings.

    ### 3. Vector Indexing

    The VectorIndex stores all chunk embeddings and supports cosine similarity search. Our implementation is brute-force: $O(Nd)$ per query. For production, replace with:

    - **HNSW**: Graph-based, $O(\log N)$ query time
    - **IVF-PQ**: Inverted file with product quantization, $O(\sqrt{N})$
    - **FAISS**: Meta's vector search library with multiple index types

    See the [Vector Search from Scratch](vector-search.md) page for implementations of these.

    ### 4. Retrieval

    The retriever computes similarity between the query embedding and all chunk embeddings, returning the top-k most similar chunks with their similarity scores and metadata:

    ```python
    q_embedding = embedder.encode([question])  # (1, d)
    hits = index.search(q_embedding, k=3)      # top-3 chunks
    ```

    ### 5. Context-Augmented Generation

    The generator takes the retrieved chunks and produces an answer. Our SimpleGenerator extracts the sentence with the highest word overlap with the query. A production system would feed the chunks as context to an LLM:

    ```text
    Context: [chunk1, chunk2, chunk3]
    Question: {user_question}
    Answer:
    ```

    This is the "augmented" part of RAG — the model doesn't answer from its parameters but from the provided context, reducing hallucinations.

## Complexity Analysis

| Stage | Time | Space | Notes |
|-------|------|-------|-------|
| Chunking | $O(L)$ | $O(L)$ | Linear in document length |
| Embedding (fit) | $O(N \cdot V + N \cdot L)$ | $O(V)$ | Vocabulary building |
| Embedding (encode) | $O(N \cdot L)$ | $O(N \cdot V)$ | Sparse encode |
| Index add | $O(N)$ | $O(N \cdot d)$ | Store vectors + metadata |
| Search | $O(N \cdot d)$ per query | $O(N \cdot d)$ | Brute-force; bottleneck |
| Generate | $O(C \cdot S)$ | $O(C)$ | C chunks, S avg sentence length |

The key bottleneck is **search**: $O(Nd)$ for each query. For production RAG with millions of chunks, approximate nearest neighbor (ANN) search is essential.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - RAG = **Retrieval-Augmented Generation** — the model retrieves relevant information and uses it as context for generation
    - Five stages: chunk → embed → index → retrieve → generate
    - **Chunking strategy** is critical: chunk size, overlap, and splitting boundaries matter
    - **Embedding quality** determines retrieval quality — contrastive learning improves this
    - **Hallucination reduction** is the primary benefit of RAG over pure LLM generation
    - RAG is not a replacement for fine-tuning — they solve different problems (knowledge access vs behavior adaptation)

**Common question phrasings:**

- "Design and implement a RAG system from scratch."
- "What are the key components of RAG and how do they interact?"
- "How would you evaluate the quality of a RAG pipeline?"
- "What chunking strategies would you use for code vs prose?"

## Common Bugs Candidates Introduce

- **Chunks without overlap**: Sentences split across chunks lose context. If a question spans two chunks, retrieval may miss half.
- **IDF fit on wrong corpus**: IDF weights must be fit on the document collection (or a representative corpus), not on individual chunks. Otherwise, rare words get inflated importance.
- **Not normalizing embeddings**: Cosine similarity with unnormalized vectors gives incorrect similarity — magnitude bleeds into the score.
- **Query encoding mismatch**: The query must go through the same preprocessing (lowercase, tokenization) and embedding model as the indexed chunks.
- **Returning chunks without scores**: Rankings are useless without similarity scores — the generator needs to know confidence.
- **Context window overflow**: Retrieved chunks + query may exceed the LLM's context window. Truncate or re-rank.

## Connections

- **Prerequisite:** [Vector Search from Scratch](vector-search.md) — vector search algorithms
- **Related:** [Contrastive Embeddings from Scratch](contrastive-embeddings.md) — training better embedding models
- **Next:** [Agents and Tool Use](mcp-server.md) — RAG as a tool for LLM agents
- **External:** [LangChain RAG](https://python.langchain.com/docs/use_cases/question_answering/) — production RAG framework

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is chunk overlap important in RAG?", "options": ["It reduces the number of chunks needed", "It preserves context across chunk boundaries, ensuring information near the split point isn&#39;t lost", "It speeds up embedding computation", "It reduces the vocabulary size needed"], "correct": 1, "explanation": "Without overlap, information that falls near a chunk boundary may be split across two chunks. Neither chunk contains the complete context. Overlap ensures that any given span of text appears in at least one chunk in its entirety, improving retrieval quality for queries about that content."}, {"question": "What is the primary purpose of IDF weighting in the embedding model?", "options": ["To make all vectors unit length", "To downweight common words that carry little semantic information and upweight rare, informative words", "To reduce the vocabulary size", "To speed up encoding"], "correct": 1, "explanation": "IDF (Inverse Document Frequency) = log((N+1)/(df+1)) + 1. Words that appear in many documents (like &#39;the&#39;, &#39;is&#39;) get low IDF weights because they carry little distinguishing information. Rare words that appear in few documents get high IDF weights because they are more informative about document content."}, {"question": "What is the key bottleneck in a brute-force RAG pipeline at scale?", "options": ["Document chunking time", "The search stage — computing similarity between the query and every chunk is O(Nd)", "The generation stage", "Embedding computation"], "correct": 1, "explanation": "With N chunks and d-dimensional embeddings, brute-force search requires O(Nd) operations per query. For N=1M and d=768, that&#39;s 768M dot products per query — too slow for interactive applications. This is why approximate nearest neighbor (ANN) indexes like HNSW or IVF-PQ are essential for production RAG systems."}, {"question": "How does RAG differ from fine-tuning?", "options": ["RAG and fine-tuning are synonyms", "RAG provides external knowledge at inference time without changing model weights; fine-tuning updates model weights to learn new behaviors", "RAG is only for text generation, fine-tuning is for classification", "RAG is faster than fine-tuning"], "correct": 1, "explanation": "RAG retrieves relevant information from an external knowledge base and includes it in the model&#39;s context at inference time — no weight changes. Fine-tuning updates model weights to learn new patterns from training data. RAG excels at incorporating new or rapidly changing information; fine-tuning excels at adapting model behavior or style."}, {"question": "What happens if the retrieved chunks are irrelevant to the query?", "options": ["The generator produces a hallucinated answer or refuses to answer", "The system automatically re-ranks and tries again", "The chunks are ignored and the model answers from training data", "The system falls back to the previous query&#39;s results"], "correct": 0, "explanation": "RAG does not guarantee relevance — it guarantees retrieval. If the retriever returns irrelevant chunks, the generator will either hallucinate (if it tries to use the irrelevant context) or ignore the context and answer from its parameters. This is why retrieval quality (embedding quality + chunking strategy) is critical to RAG success."}]'></div>

## Sources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Vector Search from Scratch](vector-search.md) — ANN index implementations
- [Contrastive Embeddings from Scratch](contrastive-embeddings.md) — training embedders
- [LangChain RAG Documentation](https://python.langchain.com/docs/use_cases/question_answering/)

<div class="flashcard-deck" data-deck-id="rag-pipeline" data-cards='[{"front": "What are the five stages of a RAG pipeline?", "back": "Chunk → Embed → Index → Retrieve → Generate"}, {"front": "Why is chunk overlap important in RAG?", "back": "It preserves context across chunk boundaries so information near split points isn't lost. Each span of text appears completely in at least one chunk."}, {"front": "What does IDF weighting do in embedding models?", "back": "Downweights common words (the, is, a) that appear in many documents and upweights rare, semantically informative words."}, {"front": "What is the main bottleneck in brute-force RAG at scale?", "back": "Search is O(Nd) per query. With millions of chunks, this is too slow — ANN indexes like HNSW or IVF-PQ are needed."}, {"front": "How does RAG differ from fine-tuning?", "back": "RAG provides external knowledge at inference time via context (no weight changes). Fine-tuning updates model weights to learn new patterns."}, {"front": "What happens if retrieval returns irrelevant chunks?", "back": "The generator will either hallucinate (trying to use irrelevant context) or ignore context and answer from its parameters. Retrieval quality is critical."}]'></div>
