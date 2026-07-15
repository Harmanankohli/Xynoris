---
title: Few-Shot Prompting
tags:
  - genai
  - prompt-engineering
  - few-shot
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Few-Shot Prompting

## TL;DR

Few-shot prompting is the bridge between zero-shot simplicity and fine-tuning permanence — it teaches the model a task with just $k$ examples, no gradient updates needed. The model infers the pattern via in-context learning, but success depends heavily on example selection, ordering, and formatting. The right $k$ balances task performance against context window limits and cost.

## Intuition

Imagine you're tutoring a student who's never seen a particular type of word problem. You wouldn't just describe the problem format abstractly — you'd show them two or three worked examples, then let them try one. Few-shot prompting is the same idea. The model has seen billions of tokens during pre-training and has a general capability for pattern matching, but it needs a few concrete demonstrations to lock onto your specific task format. The examples aren't "training" the model — they're *activating* a capability that already exists in the weights.

## How It Works

### The Mechanics

A $k$-shot prompt consists of $k$ demonstration pairs $(x_i, y_i)$ followed by the query $x_{k+1}$:

```text
Input: "This movie was fantastic!" -> Output: positive
Input: "Terrible waste of time." -> Output: negative
Input: "The cinematography was stunning but the plot was thin." -> Output:
```

The model generates a continuation that follows the established pattern. Under the hood, this is autoregressive language modeling — the model predicts the most likely next tokens given the full context, which includes the demonstrations.

### Example Selection Strategies

The choice of which examples to include is the single most impactful decision in few-shot prompting.

**Random sampling**: Select $k$ examples uniformly from a pool. Simple baseline, often surprisingly effective when the pool is high-quality.

**Similarity-based selection**: Choose examples most similar to the query using embedding distance. Compute embeddings for all candidate examples, then select the $k$ nearest neighbors to the query:

$$\text{selected} = \text{top-}k_{x_i \in D} \left[ \cos(\mathbf{e}_{x_i}, \mathbf{e}_{x_{k+1}}) \right]$$
<!-- eli5-skip: notation restatement -->

This is the most common production strategy. Tools like `sentence-transformers` make embedding computation cheap.

**Diversity-based selection**: Choose examples that cover the input space. Use Maximal Marginal Relevance (MMR) to balance similarity and diversity:

$$\text{MMR}(x_i) = \lambda \cdot \text{sim}(x_i, x_{\text{query}}) - (1 - \lambda) \cdot \max_{x_j \in S} \text{sim}(x_i, x_j)$$
<!-- eli5-skip: notation restatement -->

where $S$ is the set of already-selected examples and $\lambda \in [0, 1]$ controls the similarity-diversity trade-off.

**Stratified sampling**: Ensure balanced representation of classes or categories. If the task has 3 output classes, include examples from each class proportionally.

### Ordering Effects

Example order significantly impacts performance. The **recency bias** in transformer attention means later tokens receive disproportionate weight.

- **Best-to-last**: Place the most similar or highest-quality example last. This consistently improves results.
- **Chronological**: Random order is a weaker baseline than any intentional ordering.
- **Anti-hierarchical**: Liu et al. (2022) showed that putting the most representative example first and the most similar example last outperforms other orderings.

### Formatting

The format of demonstrations matters as much as content:

```text
# Good: clear delimiter, consistent structure
Review: "Great product!" -> Sentiment: positive
Review: "Awful experience." -> Sentiment: negative

# Bad: ambiguous boundaries, inconsistent formatting
"Great product!" is positive.
negative for "Awful experience."
```

Best practices:
- Use consistent delimiters (arrows, colons, XML tags)
- Include a task prefix before the examples
- Separate examples with newlines
- Match the output format exactly — if you want JSON, demonstrate JSON

## Key Equations

Few-shot prompting performs **in-context learning** (ICL). The model computes the conditional probability.

$$P(y_{k+1} \mid x_1, y_1, \ldots, x_k, y_k, x_{k+1}) = \prod_{t=1}^{|y_{k+1}|} P(y_{k+1,t} \mid \text{context}, y_{k+1,<t})$$
<!-- eli5-skip: notation restatement -->

where the context includes all demonstration pairs. The model generates each output token autoregressively.

The effective "learning" happens through attention. The query tokens attend to demonstration tokens, and the attention pattern implicitly performs a form of gradient-free adaptation. Min et al. (2022) showed that the *format* of demonstrations matters more than the *correctness* — even with random labels, ICL performs reasonably if the input distribution matches.

For similarity-based example selection, the embedding model computes:

$$\mathbf{e}_x = f_{\text{enc}}(x) \in \mathbb{R}^d$$
<!-- eli5-skip: notation restatement -->

and example relevance is measured by cosine similarity:

$$\text{sim}(x_i, x_j) = \frac{\mathbf{e}_{x_i} \cdot \mathbf{e}_{x_j}}{||\mathbf{e}_{x_i}|| \cdot ||\mathbf{e}_{x_j}||}$$
<!-- eli5-skip: notation restatement -->

Example relevance is determined by cosine similarity between embeddings.

## Code Implementation

```python
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

client = OpenAI()


class FewShotPrompter:
    def __init__(
        self,
        examples: list[tuple[str, str]],
        embed_model: str = "all-MiniLM-L6-v2",
    ):
        self.examples = examples
        self.encoder = SentenceTransformer(embed_model)
        self.embeddings = self.encoder.encode([x for x, _ in examples])

    def select_by_similarity(self, query: str, k: int = 3) -> list[tuple[str, str]]:
        """Select k most similar examples to the query."""
        query_emb = self.encoder.encode([query])
        sims = np.dot(self.embeddings, query_emb.T).squeeze()
        top_k = np.argsort(sims)[-k:][::-1]
        return [self.examples[i] for i in top_k]

    def select_diverse(self, query: str, k: int = 3, lambda_: float = 0.7) -> list[tuple[str, str]]:
        """Select k examples balancing similarity and diversity (MMR)."""
        query_emb = self.encoder.encode([query])
        sims = np.dot(self.embeddings, query_emb.T).squeeze()
        selected = []
        remaining = list(range(len(self.examples)))
        for _ in range(k):
            if not remaining:
                break
            if not selected:
                # First pick: most similar
                best = remaining[np.argmax(sims[remaining])]
            else:
                # MMR: balance similarity to query vs. diversity from selected
                best_idx = -1
                best_score = -float("inf")
                selected_embs = self.embeddings[[s[0] for s in selected]]
                for idx in remaining:
                    sim_to_query = sims[idx]
                    sim_to_selected = np.max(
                        np.dot(selected_embs, self.embeddings[idx])
                    )
                    score = lambda_ * sim_to_query - (1 - lambda_) * sim_to_selected
                    if score > best_score:
                        best_score = score
                        best_idx = idx
                best = best_idx
            selected.append((best, self.examples[best]))
            remaining.remove(best)
        return [ex for _, ex in selected]

    def build_prompt(
        self,
        query: str,
        k: int = 3,
        task_prefix: str = "Classify the sentiment.",
        strategy: str = "similarity",
    ) -> str:
        if strategy == "similarity":
            selected = self.select_by_similarity(query, k)
        else:
            selected = self.select_diverse(query, k)
        # Place most similar example last (recency bias)
        parts = [task_prefix, ""]
        for inp, out in selected:
            parts.append(f"Input: \"{inp}\" -> Output: {out}")
        parts.append(f"Input: \"{query}\" -> Output:")
        return "\n".join(parts)
```

## Interview Angle

Few-shot connects theory with engineering — that's why interviewers ask about it more than any other prompting topic:

- **Why does ICL work without gradient updates?** The transformer's attention mechanism effectively performs a lookup over demonstrations. Min et al. (2022) showed the model uses demonstrations to identify the label space and input distribution, not to "learn" the input-output mapping.
- **How do you select examples in production?** Embedding-based similarity search with a vector index. Pre-compute embeddings for your example pool, retrieve top-$k$ at query time.
- **What's the cost trade-off?** Each example costs ~50-200 tokens. With $k = 5$ examples and a 100-token query, your prompt is 350+ tokens before the model generates anything. At scale, example selection is a cost optimization problem.

## Common Follow-Up Questions

**Q: Few-shot vs. fine-tuning — when to use which?**
Few-shot: when the task may change, you have limited labeled data, or you need to iterate quickly. Fine-tuning: when the task is stable, you have thousands of labeled examples, and you need consistent behavior or smaller models.

**Q: Does the correctness of examples matter?**
Partially. Min et al. (2022) showed that even randomly labeled examples help with format recognition. But correct labels improve performance by 5-15% on most benchmarks. The input distribution matters more than label correctness.

**Q: How do you handle long examples that eat the context window?**
Three strategies: (1) select shorter examples, (2) summarize or truncate examples, (3) use RAG to dynamically retrieve compressed examples. In extreme cases, switch to fine-tuning.

**Q: What if my task has no labeled examples?**
Use LLM-generated examples (LLM-as-judge). Have the model generate candidate examples, filter by quality, and use those as few-shot demonstrations. This bootstraps few-shot from zero-shot.

## Common Mistakes

- **Using too many examples.** Diminishing returns hit fast. 3-5 examples typically outperform 10+ because later examples get less attention weight and the context window cost grows linearly.
- **Unbalanced examples.** If all 5 examples are positive sentiment, the model will have a strong positive bias. Always balance class representation.
- **Inconsistent formatting.** If example outputs are sometimes "positive" and sometimes "Positive" and sometimes "POSITIVE", the model's output format becomes unpredictable. Pick one and stick to it.
- **Ignoring order.** Random ordering leaves 2-5% accuracy on the table. Place the most similar or most instructive example last.
- **Embedding model mismatch.** Using a general-purpose embedding model for domain-specific similarity (e.g., medical text) gives poor retrieval. Fine-tune or choose a domain-appropriate encoder.

## Connections

- **Prompting Techniques**: Few-shot is one of three foundational prompting strategies. It's the natural next step when zero-shot fails on format or task ambiguity.
- **Chain of Thought**: Few-shot CoT combines example demonstrations with reasoning chains, yielding the strongest prompting-only approach for complex tasks.
- **Retrieval-Augmented Generation (RAG)**: RAG systems are essentially dynamic few-shot systems where examples (documents) are retrieved at query time from a knowledge base rather than hardcoded in the prompt.
- **In-Context Learning Theory**: The theoretical foundation for why few-shot works. Key papers: Garg et al. (2022) showed transformers can learn linear functions in-context; Akyürek et al. (2023) showed attention heads implement gradient descent implicitly.
- **Embeddings and Vector Search**: The infrastructure layer that powers production few-shot systems. Similarity-based example selection requires fast nearest-neighbor search over embedding spaces.
- **→ [Context Engineering](../context-engineering/index.md)**: Few-shot selection strategies intersect with context budgeting — choosing the right examples under token constraints.
- **→ [Memory & State](../agentic-systems/memory-and-state.md)**: Dynamic example selection mirrors agent memory retrieval patterns, where past interactions serve as few-shot demonstrations for future turns.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "According to Min et al. (2022), what matters more than label correctness for in-context learning performance?", "options": ["The number of examples provided", "The order of examples in the prompt", "The input distribution and format of demonstrations", "The temperature setting of the model"], "correct": 2, "explanation": "Min et al. (2022) showed that even randomly labeled examples help with format recognition and perform reasonably if the input distribution matches. The format and input distribution of demonstrations matter more than whether the labels are correct."}, {"question": "What is the recommended strategy for ordering few-shot examples to maximize performance?", "options": ["Place the most diverse example first and least similar last", "Random order since intentional ordering has no measurable effect", "Place the most similar or highest-quality example last to leverage recency bias", "Alphabetically sort examples by input text"], "correct": 2, "explanation": "Transformer attention exhibits recency bias, meaning later tokens receive disproportionate weight. Placing the most similar or most instructive example last consistently improves results because the model attends more strongly to demonstrations near the query."}, {"question": "What does Maximal Marginal Relevance (MMR) balance when selecting few-shot examples?", "options": ["Token count and output length", "Similarity to the query and diversity among selected examples", "Label correctness and prompt length", "Model confidence and retrieval latency"], "correct": 1, "explanation": "MMR balances similarity to the query against diversity from already-selected examples using a lambda parameter. The formula penalizes candidates that are too similar to already-selected examples, ensuring the demonstration set covers the input space well."}, {"question": "Why does few-shot prompting work without any gradient updates to the model?", "options": ["The model secretly updates its weights during inference", "The transformer attention mechanism performs a lookup over demonstrations, activating pre-existing capabilities", "Few-shot examples are compiled into model-specific instructions", "The model uses a separate retrieval system for few-shot tasks"], "correct": 1, "explanation": "Few-shot prompting works through in-context learning where the transformer attention mechanism effectively performs a lookup over the demonstrations. The examples activate capabilities that already exist in the model weights from pre-training, without any gradient-based learning."}, {"question": "What is a common mistake when scaling up the number of few-shot examples?", "options": ["Using too few examples always hurts performance", "Adding more examples beyond 3-5 yields diminishing returns as later examples get less attention weight and context cost grows linearly", "Few-shot examples should always match the test distribution exactly", "More examples always improve accuracy without any downside"], "correct": 1, "explanation": "Diminishing returns hit fast with few-shot examples. 3-5 examples typically outperform 10+ because later examples receive less attention weight in the transformer, and the linear growth in context window cost increases latency and expense without proportional quality gain."}]'></div>

<div class="flashcard-deck" data-deck-id="few-shot-prompting" data-cards='[{"front": "What is Maximal Marginal Relevance (MMR)?", "back": "A selection strategy balancing similarity to the query against diversity among selected examples using a lambda parameter."}, {"front": "What matters more than label correctness for in-context learning?", "back": "The input distribution and format of demonstrations. Even randomly labeled examples help if the input distribution matches."}, {"front": "How should you order few-shot examples?", "back": "Place the most similar example last to leverage recency bias. The model attends more strongly to recent demonstrations."}, {"front": "How do you select few-shot examples in production?", "back": "Embedding-based similarity search. Pre-compute embeddings for the example pool; retrieve top-k nearest neighbors at query time."}, {"front": "Few-shot vs. fine-tuning: when do you use each?", "back": "Few-shot for changing tasks or limited data. Fine-tuning for stable tasks with thousands of labeled examples."}, {"front": "What if you have no labeled examples?", "back": "Use LLM-generated examples. Have the model generate candidates, filter by quality, and use them as few-shot demonstrations."}]'></div>

