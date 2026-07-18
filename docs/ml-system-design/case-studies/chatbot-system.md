---
title: Design a Chatbot System
tags:
  - ml-system-design
  - case-studies
  - chatbot
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Chatbot System

???+ eli5 "🧸 Explain Like I'm 5"
    A chatbot system answers customer questions automatically — "where's my order?" or "how do I reset my password?" — before routing tricky ones to a human. The design challenge is building a system that understands a wide range of questions, gives accurate answers, tracks conversation state across multiple messages, and hands off cleanly when it's stumped. Getting the 70% of routine questions right saves enormous human support cost.

## Problem Statement

Design an AI-powered chatbot system for a customer support platform handling 1M+ conversations per day across web, mobile, and messaging channels. The chatbot must handle common queries autonomously (target: 70% resolution rate), escalate complex issues to human agents with context, and continuously improve from feedback. Response latency must be under 2 seconds for the first token.

## Clarifying Questions to Ask

- **Domain**: Is this a general-purpose chatbot or domain-specific (e.g., customer support for e-commerce, banking, healthcare)? Domain specificity affects knowledge base design.
- **Autonomy vs. safety**: How do we balance autonomous responses with the risk of hallucination or incorrect advice? What's the cost of a wrong answer?
- **Integration**: Does the chatbot need to take actions (check order status, process refunds, book appointments) or only answer questions?
- **Tone & personality**: Should the chatbot have a consistent persona? Should it mimic the brand voice?
- **Escalation criteria**: What triggers a handoff to a human agent? User frustration, confidence threshold, explicit request, or policy constraints?

## High-Level Architecture

```mermaid
graph LR
    A[User Message] --> B[API Gateway]
    B --> C[Session Manager]
    C --> D[Intent Classifier]
    C --> E[Conversation Memory]
    
    D --> F{Routing Decision}
    F -->|FAQ / Knowledge| G[RAG Pipeline<br/>Retrieval + LLM]
    F -->|Transactional| H[Action Agent<br/>API Calls]
    F -->|Chitchat| I[General LLM<br/>Response]
    F -->|Escalation| J[Human Handoff]
    
    G --> K[Response Generator<br/>LLM]
    H --> K
    I --> K
    
    K --> L[Response Safety<br/>Filter]
    L --> M[Response to User]
    
    E --> K
    
    N[Knowledge Base<br/>Documents] --> O[Embedding Index]
    O --> G
    
    P[Conversation Logs] --> Q[Analytics Pipeline]
    Q --> R["Feedback &<br/>Retraining"]
    R --> D
    R --> O
    
    S[Agent Dashboard] --> J
    J --> T[Human Agent<br/>with Context]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **multi-component conversational AI system** combining:

1. **Intent classification**: Multi-class classification to route the conversation to the appropriate handler (FAQ, transactional, chitchat, escalation).
2. **Retrieval-Augmented Generation (RAG)**: Retrieve relevant knowledge base passages and generate answers grounded in retrieved context.
3. **Dialogue state tracking**: Maintain conversation context across multiple turns for coherent multi-turn conversations.
4. **Action execution**: Map user intents to API calls (check order, process return) via function calling / tool use.
5. **Safety classification**: Detect and filter harmful, off-topic, or hallucinated responses.

### Objective Function

- **Intent classification**: Cross-entropy over intent categories.
- **RAG retrieval**: Contrastive loss (InfoNCE) for learning query-passage relevance.
- **Response generation**: Standard autoregressive language modeling loss, further fine-tuned with RLHF (Reinforcement Learning from Human Feedback) or DPO (Direct Preference Optimization) for helpfulness and safety.
- **Safety classifier**: Binary cross-entropy (safe vs. unsafe) with high recall weighting for unsafe class.

### Evaluation Metrics

| Component | Metrics |
|-----------|---------|
| Intent classification | Accuracy, F1 per intent, confusion matrix |
| Retrieval | Recall@10, MRR, NDCG@5 |
| Response quality | Human evaluation (accuracy, helpfulness, fluency), hallucination rate |
| End-to-end | Resolution rate, escalation rate, CSAT score, average turns to resolution |
| Safety | Unsafe response rate (target: <0.1%), refusal accuracy |
| Latency | Time to first token (TTFT), time between tokens (TBT), total response time |

## Step 2: Data

### Data Sources

- **Historical conversations**: 50M+ past support conversations with resolution labels, CSAT ratings, and agent notes.
- **Knowledge base**: 10K+ FAQ articles, product documentation, policy documents, troubleshooting guides.
- **Structured data**: Order database, account information, product catalog, billing system APIs.
- **Human feedback**: CSAT ratings (1-5), thumbs up/down on bot responses, agent feedback on escalated conversations.
- **Annotation data**: 500K+ conversation turns with intent labels, entity annotations, and quality ratings.

### Feature Engineering

- **Conversation features**: Number of turns, user sentiment trajectory, topic shifts, detected frustration signals (repeated questions, negative sentiment).
- **User features**: Account type, subscription tier, history of previous interactions, preferred language.
- **Knowledge features**: Passage relevance scores, freshness (last updated date), source authority.
- **Context features**: Time of day, channel (web/mobile/chat), device type, current page URL (for web).

### Knowledge Base Construction

- **Document processing**: Chunk FAQ/docs into 300-500 token passages with metadata (topic, product, last_updated).
- **Embedding**: Encode passages with E5-Large (335M params) for dense retrieval.
- **Indexing**: Store in vector database (Qdrant or Pinecone) with HNSW index. Update embeddings when documents change.
- **Quality filtering**: Remove outdated articles, merge duplicates, flag contradictions.

## Step 3: Model

### Intent Classifier

- **Model**: Fine-tuned DeBERTa-V3-Large (350M params) with 20 intent categories.
- **Categories**: FAQ, order_status, return_refund, billing, technical_support, product_info, complaint, chitchat, escalation_request, off_topic, and 10 more domain-specific intents.
- **Training**: 500K labeled conversation turns. Fine-tune with linear learning rate schedule.
- **Inference**: ~10ms per turn on CPU (ONNX).

### RAG Pipeline

**Retrieval stage**:
- **Dense retrieval**: E5-Large embedding (1024-d). Query embedding computed at serving time (~5ms). ANN search over 100K+ passage embeddings in Qdrant (~10ms for top-20).
- **Sparse retrieval**: BM25 over the same passages via Elasticsearch (~10ms for top-20). Captures exact keyword matches that dense retrieval may miss.
- **Fusion**: Reciprocal Rank Fusion (RRF) to merge dense and sparse results. Return top-10 passages.

**Reranking stage**:
- **Cross-encoder**: MiniLM-L6 (22M params) reranks top-10 passages by relevance to the user query. ~5ms per pair on CPU. Total: ~50ms for 10 passages.

**Generation stage**:
- **LLM**: Fine-tuned Llama-3-8B (or Mistral-7B) with 4-bit quantization (AWQ). Generate response using top-5 passages as context.
- **Prompt template**: System prompt (persona + instructions) + conversation history + retrieved context + user query.
- **Fine-tuning**: LoRA fine-tuning on 1M domain-specific (query, context, answer) triples. RLHF with 10K human preference pairs for alignment.
- **Inference**: ~500ms for full response (256 tokens max) via vLLM with continuous batching.

### Dialogue State Tracking

- **Approach**: Maintain a structured conversation state as a JSON object updated each turn:
  ```json
  {
    "intent": "return_refund",
    "entities": {"order_id": "ORD-12345", "item": "blue sneakers"},
    "sentiment": "frustrated",
    "turn_count": 3,
    "resolution_status": "in_progress"
  }
  ```
- **Update mechanism**: LLM extracts entities and updates state each turn. State is prepended to the context for response generation.

### Action Agent (Tool Use)

- **Architecture**: Function-calling LLM agent with access to predefined tools:
  - `check_order_status(order_id)` → API call to order service
  - `process_return(order_id, item_id, reason)` → API call to return service
  - `get_billing_info(account_id)` → API call to billing service
  - `lookup_product(query)` → product catalog search
- **Implementation**: LLM generates structured function calls (JSON) based on user intent. Results are fed back into the LLM context for response generation.
- **Safety**: All API calls go through a permission layer. Read-only actions (check status) are auto-approved. Write actions (process refund) require confirmation or human approval.

### Safety Classifier

- **Model**: Fine-tuned DeBERTa-base (86M params) for response safety classification.
- **Categories**: Safe, harmful_content, hallucination_risk, off_topic, pii_leakage, policy_violation.
- **Threshold**: If any unsafe category > 0.8, block the response and generate a safe fallback.
- **Inference**: ~5ms on CPU.

## Step 4: Serving & Inference

### Serving Flow

```text
User message arrives (1M conversations/day, ~50 turns avg, ~50M turns/day ≈ 580 turns/sec)
  → Session Manager (load conversation state): ~5ms
  → Intent Classification (DeBERTa ONNX): ~10ms
  → Routing Decision: <1ms
  → RAG Pipeline (if FAQ):
      → Dense retrieval (Qdrant): ~10ms
      → Sparse retrieval (Elasticsearch): ~10ms
      → RRF fusion: ~2ms
      → Cross-encoder reranking: ~50ms
      → LLM generation (vLLM): ~500ms (TTFT ~200ms)
  → Safety classification: ~5ms
  → Stream response to user
  → Total: <1 sec TTFT, <2 sec full response
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Conversations/day | 1M |
| Turns/day | 50M |
| Turns/sec (peak) | 1,000 |
| TTFT latency | <500ms |
| Full response latency | <2 sec |
| Knowledge base passages | 100K+ |
| Vector index size | 100K × 1024-d ≈ 400MB |
| LLM (Llama-3-8B) | 8B params, 4-bit quantized = ~4GB |
| Intent classifier | 350M params |
| Reranker | 22M params |
| Resolution rate (autonomous) | 70% target |
| Escalation rate | 30% |

### Infrastructure

- **LLM serving**: vLLM on 8x A10G GPUs. Continuous batching handles 200 concurrent requests. Quantized (AWQ 4-bit) for 2x throughput.
- **Retrieval**: Qdrant cluster (3 nodes) for vector search, Elasticsearch (5 nodes) for BM25.
- **Session store**: Redis for conversation state (TTL: 24 hours). DynamoDB for conversation history persistence.
- **API layer**: Kubernetes with 50 pods for the intent classifier + RAG pipeline. HPA scales based on request rate.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Intent classification**: 50K labeled test set. Target: >95% accuracy.
- **RAG quality**: 5K QA pairs with reference answers. Evaluate ROUGE-L, BERTScore, and human ratings.
- **Safety**: 10K adversarial prompts. Target: <0.1% unsafe response rate.
- **Hallucination**: 1K pairs where the answer should be "I don't know." Measure refusal accuracy.

### Human Evaluation

- Weekly evaluation of 500 random conversations by human reviewers. Score:
  - **Accuracy**: Is the answer factually correct?
  - **Helpfulness**: Does it address the user's need?
  - **Tone**: Is it appropriate and empathetic?
  - **Hallucination**: Does it contain fabricated information?

### A/B Testing

- **Metrics**: Resolution rate, CSAT, escalation rate, average handling time, user return rate.
- **Variants**: Different LLMs, different retrieval strategies, different prompt templates, different escalation thresholds.
- **Duration**: 7 days minimum per experiment.

### Continuous Improvement

- **Feedback loop**: CSAT ratings and thumbs up/down feed into RLHF training data.
- **Conversation analysis**: Weekly review of escalated conversations. Identify patterns where the bot fails and update the knowledge base or intent categories.
- **Knowledge freshness**: Monitor knowledge base staleness. Alert if articles haven't been updated in 90+ days.

## Step 6: Edge Cases & Scale

### Multi-Turn Context

- Long conversations (>10 turns) can exceed LLM context limits. Strategy:
  - Summarize older turns into a condensed context every 5 turns.
  - Maintain a structured state object that captures key entities and decisions.
  - Use a sliding window of the last 5 full turns + the state summary.

### Hallucination Mitigation

- RAG grounds responses in retrieved documents, reducing but not eliminating hallucination.
- Post-generation fact-checking: compare generated claims against retrieved passages. Flag unsupported claims.
- Explicit "I don't know" training: teach the model to say "I'm not sure" when confidence is low or no relevant passage is found.

### Frustration Detection

- Detect user frustration via:
  - Repeated questions (same intent detected 3+ times).
  - Negative sentiment trajectory (sentiment dropping over turns).
  - Explicit frustration signals ("this is useless," "let me talk to a human").
- Auto-escalate when frustration is detected, even if the bot could technically continue.

### Multilingual Support

- Use a multilingual LLM (e.g., Llama-3 multilingual variant) or translation layer.
- Knowledge base: store passages in the original language and use cross-lingual retrieval (E5 multilingual embeddings).

### Peak Traffic

- Viral events or outages can cause 10x traffic spikes. Auto-scale LLM serving pods. Queue non-urgent requests. Prioritize active conversations over new ones.

## Common Mistakes

1. **No grounding (pure generative)**: A chatbot that generates answers without retrieving from a knowledge base will hallucinate. Always use RAG for factual Q&A.
2. **Over-escalating**: If the bot escalates 50%+ of conversations, it's not providing value. Tune the confidence threshold and improve the knowledge base before giving up.
3. **Ignoring conversation context**: Treating each turn independently leads to repetitive and incoherent responses. Always pass conversation history and state to the LLM.
4. **No safety layer**: LLMs can generate harmful content, leak PII, or provide incorrect advice with high confidence. Always run a safety classifier before sending responses.
5. **Static knowledge base**: Products change, policies update, and new issues emerge. A stale knowledge base leads to incorrect answers. Automate knowledge base updates and monitor freshness.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 1M conversations/day, 70% resolution rate, <2 sec response, multi-channel |
| 3-7 min | System Architecture | Intent classification → routing → RAG/agent/escalation → safety → response |
| 7-12 min | RAG Pipeline | Dense + sparse retrieval, cross-encoder rerank, LLM generation with context |
| 12-16 min | Action Agent | Function calling for transactions, permission layer, confirmation flow |
| 16-19 min | Dialogue Management | State tracking, multi-turn context, frustration detection |
| 19-23 min | Safety & Quality | Hallucination mitigation, safety classifier, PII detection |
| 23-27 min | Serving & Scale | vLLM continuous batching, 500ms TTFT, session store, auto-scaling |
| 27-30 min | Evaluation & Iteration | Human evaluation, CSAT feedback loop, knowledge freshness monitoring |

## Walkthrough

???+ example "Step 1: Requirements"

    System handles 1M conversations/day (~50M turns/day, 1K turns/sec peak) with a target 70 % autonomous resolution rate. First-token latency must stay under 500ms; full response under 2s. The chatbot spans web, mobile, and messaging channels, covering FAQ, transactional (order status, refunds), and chitchat intents. Escalation to human agents must include full conversation context.

??? example "Step 2: Metrics"

    | Component | Metric | Target |
    |-----------|--------|--------|
    | Intent classification | Accuracy / F1 per intent | > 95 % |
    | Retrieval | Recall@10, MRR, NDCG@5 | Recall@10 > 0.90 |
    | Response quality | Hallucination rate, human eval | < 1 % hallucination |
    | End-to-end | Resolution rate, CSAT, avg turns | > 70 %, > 4.2 CSAT, < 5 turns |
    | Safety | Unsafe response rate | < 0.1 % |

??? example "Step 3: Data & Features"

    50M+ historical support conversations with resolution labels, CSAT ratings, and agent notes. Knowledge base of 10K+ FAQ articles chunked into 300–500 token passages and indexed via E5-Large embeddings in Qdrant (100K+ passages). 500K annotated conversation turns for intent classification (20 categories). User features include account type, history, sentiment trajectory; conversation features track topic shifts, frustration signals, and resolution status.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User Message] --> B[Intent Classifier<br/>DeBERTa-V3-Large]
        B --> C{Routing}
        C -->|FAQ| D[RAG Pipeline]
        C -->|Transactional| E[Action Agent]
        C -->|Chitchat| F[General LLM]
        D --> G[Llama-3-8B<br/>Response Gen]
        E --> G
        F --> G
        G --> H[Safety Filter<br/>DeBERTa-base]
        H --> I[Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    Intent classifier is a fine-tuned DeBERTa-V3-Large (350M params, ~10ms inference). RAG pipeline uses dense (E5-Large) + sparse (BM25) retrieval fused via RRF, then cross-encoder reranking (MiniLM-L6) on top-10 passages. Generation uses LoRA fine-tuned Llama-3-8B (4-bit AWQ quantized, ~500ms full response). Action agent calls APIs via function calling with a permission layer. Safety classifier runs post-generation (~5ms).

??? example "Step 5: Serving & Monitoring"

    LLM served via vLLM on 8× A10G GPUs with continuous batching (200 concurrent requests). Qdrant cluster (3 nodes) for vector search; Elasticsearch (5 nodes) for BM25. Session state in Redis (24h TTL). Kubernetes HPA scaling. **Monitoring:** weekly human eval of 500 conversations (accuracy, helpfulness, tone, hallucination), CSAT feedback loop retrains RLHF data, knowledge freshness alerts for articles > 90 days stale. A/B tests run for 7+ days on resolution rate, CSAT, and escalation rate.

<div class="quiz" data-questions='[{"question": "Why does the chatbot system use RAG (Retrieval-Augmented Generation) instead of pure generative responses?", "options": ["RAG is faster than pure generation", "RAG grounds responses in retrieved knowledge base documents, reducing hallucination and ensuring factual accuracy for customer support", "RAG eliminates the need for a safety classifier", "RAG requires less training data than fine-tuning a generative model"], "correct": 1, "explanation": "Pure generative chatbots hallucinate confidently. RAG retrieves relevant knowledge base passages and conditions the LLM response on them, grounding answers in factual content and reducing the risk of fabricated information."}, {"question": "How does the system detect user frustration and what action does it take?", "options": ["It measures response latency and escalates if the bot is slow", "It detects repeated questions, negative sentiment trajectory, and explicit frustration signals, then auto-escalates to a human agent", "It asks the user to rate their satisfaction after every turn", "It transfers to a human only when the user explicitly requests it"], "correct": 1, "explanation": "Frustration is detected through repeated intents (same question 3+ times), declining sentiment over turns, and explicit signals like this is useless. When detected, the system auto-escalates to a human agent with full conversation context."}, {"question": "What retrieval fusion strategy does the system use to combine dense and sparse search results?", "options": ["Simple average of scores from both retrievers", "Reciprocal Rank Fusion (RRF) to merge dense embedding and BM25 sparse results", "Always prefer dense retrieval results over sparse", "Random selection between dense and sparse results"], "correct": 1, "explanation": "RRF merges results from dense retrieval (semantic similarity via embeddings) and sparse retrieval (exact keyword matches via BM25) by combining their rank positions. This captures both semantic relevance and exact keyword matches."}, {"question": "Why is the safety classifier run on LLM-generated responses before they are sent to users?", "options": ["To improve the grammatical quality of responses", "To detect and block harmful content, hallucination risks, PII leakage, and policy violations before the user sees them", "To reduce the latency of response delivery", "To classify the intent of the user message"], "correct": 1, "explanation": "LLMs can generate harmful content, leak PII, or produce hallucinated advice with high confidence. The safety classifier acts as a guardrail, blocking responses that exceed an unsafe category threshold and generating safe fallbacks instead."}, {"question": "How does the system handle multi-turn conversations that exceed LLM context limits?", "options": ["It starts a new conversation and loses previous context", "It summarizes older turns into condensed context every 5 turns, maintains a structured state object, and uses a sliding window of the last 5 full turns plus the state summary", "It truncates the earliest turns without summarization", "It increases the LLM context window dynamically"], "correct": 1, "explanation": "Long conversations are managed by periodically summarizing older turns into a condensed representation, maintaining a structured JSON state with key entities and decisions, and feeding the LLM the last 5 full turns plus the summary to stay within context limits."}]'></div>
