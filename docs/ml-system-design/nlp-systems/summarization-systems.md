---
title: "Summarization Systems"
tags:
  - ml-system-design
  - nlp-systems
  - summarization
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Summarization Systems

> **Problem**: Design a system to summarize meetings, documents, and articles — supporting extractive and abstractive approaches, meeting transcription with speaker diarization, long-document processing, and faithfulness guarantees.

???+ eli5 "🧸 Explain Like I'm 5"
    A summarization system condenses a 2-hour meeting recording or a 50-page report into a concise summary — identifying the key decisions, action items, and arguments so you don't have to read everything. The engineering challenge is faithfulness: LLMs can generate fluent-sounding summaries that misrepresent what was actually said. For meeting transcription specifically, you also need speaker diarization — figuring out who said what — before you can even begin summarizing.

## Requirements

### Functional
- Summarize documents of varying lengths (100 words to 100K words)
- Meeting summarization from audio (transcription → diarization → summarization)
- Multiple summary types: executive summary, key points, action items, decisions
- Support for multi-document summarization (synthesize across multiple sources)
- Faithfulness guarantees: summary must be grounded in source material

### Non-Functional
- **Latency**: < 5s for short documents (< 2K tokens); < 30s for long documents
- **Scale**: 1M+ documents/day; 100K+ meetings/day
- **Faithfulness**: < 5% hallucination rate (verified by human evaluation)
- **Compression ratio**: 10:1 to 50:1 depending on source length
- **Availability**: 99.9% uptime

## Architecture Overview

```mermaid
flowchart TB
    subgraph Input Sources
        A[Documents<br/>PDF, Word, HTML] --> B[Document Parser]
        C[Meeting Audio<br/>Zoom, Teams, Meet] --> D[ASR Pipeline]
        D --> E[Speaker Diarization]
        E --> F[Meeting Transcript]
        F --> B
        G[Articles<br/>news, research papers] --> B
    end

    subgraph Processing Pipeline
        B --> H["Content Classifier<br/>type: meeting, doc, article"]
        H --> I{Document Length}
        I -->|Short < 2K tokens| J[Direct Summarization<br/>single-pass model]
        I -->|Long 2K-100K tokens| K[Hierarchical Summarization<br/>chunk → aggregate]
        I -->|Multi-document| L[Cross-document Fusion<br/>then summarize]
    end

    subgraph Summarization Engine
        J & K & L --> M[Summary Generator<br/>fine-tuned model or LLM]
        M --> N[Post-Processor<br/>dedup, format, extract actions]
        N --> O[Faithfulness Checker<br/>NLI-based verification]
        O --> P{Faithful?}
        P -->|Yes| Q[Deliver Summary]
        P -->|No| R[Regenerate with<br/>stricter constraints]
        R --> M
    end

    subgraph Output
        Q --> S[Summary Store]
        S --> T[API / Email / Slack Integration]
        S --> U[Search Index]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Extractive vs Abstractive

### Comparison

| Dimension | Extractive | Abstractive |
|-----------|-----------|-------------|
| Method | Select important sentences | Generate new sentences |
| Faithfulness | Always faithful (copied from source) | May hallucinate |
| Quality | Can be choppy, redundant | More fluent, coherent |
| Speed | Faster (scoring sentences) | Slower (generation) |
| Use case | Legal, medical (where fidelity matters) | News, meetings (readability matters) |
| Models | BERTSum, TextRank, LexRank | BART, T5, Pegasus, GPT-4 |

### Hybrid Approach

Production systems often combine both:

```text
1. Extractive pass: Select top-K sentences (reduce input by 80%)
2. Abstractive pass: Generate fluent summary from extracted sentences
3. Faithfulness check: Verify abstractive output against source
```

This gives the fluency of abstractive with a faithfulness safety net.

## Meeting Summarization

### Full Pipeline

```mermaid
flowchart LR
    A[Audio Stream] --> B[Voice Activity Detection<br/>silence removal]
    B --> C[ASR<br/>Whisper / Conformer]
    C --> D[Speaker Diarization<br/>pyannote / NeMo]
    D --> E[Speaker-Attributed Transcript]
    E --> F[Segmentation<br/>topic boundaries]
    F --> G[Segment Summarization<br/>per-topic summary]
    G --> H[Action Item Extraction<br/>who, what, when]
    G --> I[Decision Detection<br/>agreements, conclusions]
    H & I --> J[Meeting Summary]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### ASR (Automatic Speech Recognition)

| Model | Architecture | WER | Latency |
|-------|-------------|-----|---------|
| Whisper Large-v3 | Encoder-decoder Transformer | ~5% (clean) | ~1s/30s audio |
| Conformer | Conv + Transformer hybrid | ~4% (clean) | ~0.5s/30s audio |
| USM (Google) | Universal Speech Model | ~5% (multilingual) | ~1s/30s audio |

### Speaker Diarization

| Approach | Method | Accuracy |
|----------|--------|----------|
| Clustering-based | Extract speaker embeddings (x-vectors), cluster | DER ~15% |
| End-to-end | Neural diarization (EEND) | DER ~10% |
| Guided | Use meeting metadata (calendar, known participants) | DER ~5% |

**Interview tip**: Meeting summarization is a multi-stage pipeline, not a single model. Interviewers love to see you break it down: ASR → diarization → segmentation → summarization → action extraction. Each stage has its own failure modes.

### Action Item Extraction

```text
Meeting transcript:
  "Sarah: I'll update the design doc by Friday."
  "John: Let's schedule a follow-up for next Tuesday."

Extracted action items:
  - Owner: Sarah | Action: Update design doc | Due: Friday
  - Owner: John | Action: Schedule follow-up meeting | Due: Next Tuesday
```

This is essentially a structured extraction task (NER + relation extraction) applied to meeting transcripts.

## Long Document Summarization

### The Context Window Problem

| Document Length | Strategy |
|----------------|----------|
| < 2K tokens | Direct summarization (fits in context) |
| 2K-8K tokens | Sliding window with overlap |
| 8K-100K tokens | Hierarchical: chunk → summarize chunks → aggregate |
| > 100K tokens | Map-reduce: parallel chunk summaries → final synthesis |

### Hierarchical Summarization

```mermaid
flowchart TB
    A[Long Document<br/>50K tokens] --> B[Chunk into<br/>5K-token segments]
    B --> C1[Summarize Chunk 1]
    B --> C2[Summarize Chunk 2]
    B --> C3[Summarize Chunk N]
    C1 & C2 & C3 --> D[Concatenate Chunk Summaries<br/>~5K tokens total]
    D --> E[Final Summarization Pass]
    E --> F[Document Summary]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key Challenges

| Challenge | Problem | Solution |
|-----------|---------|----------|
| Information loss | Chunk summaries miss cross-chunk themes | Overlap between chunks, global outline generation |
| Repetition | Same points appear in multiple chunk summaries | Deduplication post-processing, diversity-promoting decoding |
| Coherence | Final summary reads like disconnected paragraphs | Discourse-aware models, entity chains |
| Hallucination | Model "fills in" missing context | Faithfulness verification, extractive fallback |

## Multi-Document Summarization

### Use Cases

| Scenario | Input | Output |
|----------|-------|--------|
| News synthesis | 10 articles about same event | Unified event summary |
| Research review | 50 papers on a topic | Literature review |
| Customer feedback | 1000 reviews for a product | Common themes and issues |
| Legal discovery | 200 case documents | Key facts and timeline |

### Approaches

| Approach | Method | Quality | Complexity |
|----------|--------|---------|------------|
| Concatenate + summarize | Join docs, use long-context model | Good for < 10 docs | Low |
| Extract then summarize | Key sentence selection → abstractive | Good faithfulness | Medium |
| Graph-based | Build concept graph, summarize from graph | Handles redundancy well | High |
| LLM with RAG | Retrieve relevant passages, summarize with context | Flexible, good quality | Medium |

## Evaluation

### Automatic Metrics

| Metric | What It Measures | Good Score | Limitation |
|--------|-----------------|------------|------------|
| ROUGE-1 | Unigram overlap | > 0.40 | Doesn't capture meaning |
| ROUGE-2 | Bigram overlap | > 0.15 | Penalizes valid paraphrases |
| ROUGE-L | Longest common subsequence | > 0.35 | Length-sensitive |
| BERTScore | Semantic similarity via embeddings | > 0.85 | Doesn't catch hallucinations |
| Faithfulness (NLI) | Entailment from source | > 0.95 | NLI models have their own errors |
| SummaC | NLI-based factual consistency | > 0.70 | Computationally expensive |

### Hallucination Detection

```mermaid
flowchart LR
    A[Source Document] --> B[NLI Model<br/>entailment check]
    C[Generated Summary] --> B
    B --> D{Each sentence<br/>entailed by source?}
    D -->|Yes| E[Faithful]
    D -->|No| F[Hallucination<br/>flag or regenerate]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Hallucination Type | Example | Detection Method |
|-------------------|---------|-----------------|
| Intrinsic | Wrong date mentioned in source | NLI entailment check |
| Extrinsic | Information not in source at all | NLI contradiction check |
| Factual | "Revenue was $5B" when source says $500M | Entity-level verification |
| Inferential | Logical leap not supported by source | Chain-of-thought verification |

**Interview tip**: Hallucination is the #1 production risk for summarization. Always propose a faithfulness checking stage — it's what separates a toy from a production system.

## LLM-Based Summarization

### When LLMs Win

| Scenario | Why LLMs Are Better |
|----------|-------------------|
| Long documents (100K+) | Native long-context handling |
| Multi-document synthesis | Can reason across sources |
| Meeting summarization | Understands dialogue structure |
| Custom summary format | Prompt-controlled output style |
| Low-resource languages | Better multilingual generation |

### When Fine-Tuned Models Win

| Scenario | Why Fine-Tuned Models Are Better |
|----------|--------------------------------|
| High-volume batch | 100x cheaper, 10x faster |
| Consistent format | Deterministic output structure |
| Domain-specific | Trained on domain data |
| Faithfulness-critical | Can be optimized for extractive/factual modes |

### Prompt Engineering for Summarization

```text
System: You are a meeting summarizer. Given the transcript, produce:
1. Executive Summary (2-3 sentences)
2. Key Discussion Points (bullet list)
3. Decisions Made (bullet list)
4. Action Items (who, what, when)
5. Open Questions

Rules:
- Only include information explicitly stated in the transcript
- Attribute statements to speakers when possible
- Use direct quotes for critical decisions
```

## Real-World Applications

| Company | Product | Key Innovation |
|---------|---------|---------------|
| Zoom | Zoom IQ | Real-time meeting summaries with action items |
| Slack | Slack AI | Channel digest summaries, thread summaries |
| Microsoft | Copilot | Meeting, email, and document summarization |
| Notion | Notion AI | Document summarization with customizable tone |
| Otter.ai | Otter | Real-time transcription + automated summaries |

## Interview Tips

1. **Distinguish meeting vs document summarization**: Meeting summarization involves audio processing (ASR, diarization) before NLP. Document summarization starts with text. They're different systems.

2. **Long documents are the hard problem**: Short text summarization is commodity. Long-document hierarchical summarization with faithfulness guarantees — that's where the design challenge lives.

3. **Always address hallucination**: Propose a faithfulness verification stage (NLI-based or LLM-as-judge). Interviewers will ask about this.

4. **Multi-document summarization shows depth**: Discuss redundancy detection, information fusion, and how to handle conflicting information across sources.

5. **Know the metrics**: ROUGE for surface overlap, BERTScore for semantic similarity, and NLI-based faithfulness for factual consistency. Explain why ROUGE alone isn't sufficient.

6. **Discuss output format flexibility**: A single document might need an executive summary, key points, action items, or a Q&A format. Show how you'd design for multiple summary types.

7. **Production latency matters**: Summarizing a 50K-token document in < 30s requires chunking strategies and parallel processing. Don't assume you can just throw the whole document at the model.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the hybrid approach to summarization and why does it combine extractive and abstractive methods?", "options": ["Use extractive for short docs and abstractive for long docs", "Extractive pass selects top-K sentences (reduces input by 80%), then abstractive pass generates fluent summary from extracted sentences — this gives fluency of abstractive with faithfulness safety net of extractive", "Use both methods and pick the better result", "Extractive and abstractive are the same thing"], "correct": 1, "explanation": "The hybrid approach: (1) extractive pass selects important sentences (always faithful — copied from source), (2) abstractive pass generates fluent text from extracted content (more readable), (3) faithfulness check verifies abstractive output against source. This combines the best of both approaches."}, {"question": "What strategy handles documents longer than the model&#39;s context window?", "options": ["Truncate the document to fit", "Hierarchical summarization: chunk into segments, summarize each chunk, then summarize the concatenated chunk summaries", "Use a larger model", "Process each chunk independently and concatenate results"], "correct": 1, "explanation": "Hierarchical summarization: (1) chunk the document into context-fitting segments, (2) summarize each chunk independently, (3) concatenate chunk summaries, (4) produce a final summary. This handles arbitrarily long documents while maintaining coherence through the aggregation pass."}, {"question": "What is the #1 production risk for summarization systems and how should it be addressed?", "options": ["Slow inference speed", "Hallucination — the summary includes claims not in the source material. Address with NLI-based faithfulness verification that checks each claim is entailed by the source", "High computational cost", "Poor formatting"], "correct": 1, "explanation": "Hallucination is the #1 risk — summaries that include fabricated information are worse than no summary. NLI-based verification checks each summary sentence against the source for entailment. If a sentence is NOT SUPPORTED, flag it for regeneration or human review."}, {"question": "What meeting summarization pipeline stages exist beyond ASR?", "options": ["ASR is the only stage needed", "ASR → speaker diarization → topic segmentation → segment summarization → action item extraction → decision detection", "ASR → translation → summarization", "ASR → keyword extraction → summary"], "correct": 1, "explanation": "Meeting summarization is a multi-stage pipeline: (1) ASR (Whisper/Conformer) converts audio to text, (2) speaker diarization attributes text to speakers, (3) topic segmentation identifies discussion boundaries, (4) segment summarization creates per-topic summaries, (5) action item extraction identifies who/what/when, (6) decision detection finds agreements."}, {"question": "When should you use LLMs vs fine-tuned models for summarization?", "options": ["Always use LLMs for best quality", "Use LLMs for long documents, multi-document synthesis, and meeting summarization; use fine-tuned models for high-volume batch (100x cheaper, 10x faster) and consistent format requirements", "Always use fine-tuned models for cost efficiency", "The choice doesn&#39;t affect quality"], "correct": 1, "explanation": "LLMs excel at long-context handling, multi-document synthesis, and dialogue understanding. Fine-tuned models (BART, T5, Pegasus) are 100x cheaper and 10x faster for high-volume batch, produce consistent output structure, and can be optimized for extractive/factual modes where faithfulness is critical."}]'></div>

<div class="flashcard-deck" data-deck-id="summarization-systems" data-cards='[{"front": "What is the difference between extractive and abstractive summarization?", "back": "Extractive selects and combines the most important sentences from the source. Abstractive generates new sentences capturing the essence. Abstractive is more fluent but prone to hallucination; extractive is faithful but less readable."}, {"front": "What is the engineering pipeline for meeting summarization?", "back": "Audio transcription (ASR) -> Speaker diarization (who said what) -> Transcript segmentation -> Summarization (extractive or abstractive) -> Post-processing (formatting, action item extraction). Each step has latency and accuracy challenges."}, {"front": "How does the system handle long documents that exceed model context windows?", "back": "Sliding window approaches, hierarchical summarization (summarize chunks then summarize summaries), and sparse attention mechanisms (Longformer, BigBird) that scale to longer sequences."}, {"front": "What is the faithfulness challenge in abstractive summarization?", "back": "LLMs can generate fluent-sounding summaries that misrepresent what was actually said. Factual consistency evaluation (using NLI models or QA-based metrics) is essential to catch hallucinations before deployment."}, {"front": "How is summarization quality evaluated in production?", "back": "ROUGE (n-gram overlap with reference), BERTScore (embedding similarity), factuality metrics (entailment, QA consistency), and human evaluation for fluency, coherence, and faithfulness. Each metric captures different quality dimensions."}, {"front": "What is the latency requirement for real-time summarization?", "back": "Real-time summarization (e.g., live meeting notes) requires under 5-second latency. This is challenging for autoregressive models. Streaming approaches that update the summary incrementally as new text arrives are preferred."}, {"front": "How does the system handle domain-specific summarization (medical, legal)?", "back": "Domain-specific fine-tuning on in-domain corpora, specialized tokenizers for technical terms, and faithfulness verification against source documents. In high-stakes domains, extractive or hybrid approaches are preferred over pure abstractive."}]'></div>
