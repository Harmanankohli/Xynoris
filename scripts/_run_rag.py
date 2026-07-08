import sys
sys.path.insert(0, "scripts")
from _apply_eli5 import apply

repl = {
"docs/genai/rag/advanced-rag.md": {
39: "The key idea is to search with an ideal answer, not a vague question. Imagine hunting for a book whose title you only know is 'something about dogs.' Instead of searching that vague phrase, you first *write a fake book review* — 'This book trains golden retrievers, with chapters on feeding and exercise' — then search using that rich description. The match is far better because your fake review resembles a real book description. **HyDE** does exactly this: it asks the LLM to draft a fake answer first, then uses that draft as the retrieval query.",
},
"docs/genai/rag/agentic-rag.md": {
101: "The idea is to merge several ranked lists by rewarding every mention. Picture three friends each ranking the best pizza places. Friend #1 puts 'Mario's' at #2, #2 at #5, #3 omits it. **RRF** scores Mario's by adding a small reward from each list for every mention: #2 earns more than #5, and absence earns zero. The place with the most total points wins — so a spot several friends like (even at different ranks) beats one only a single friend ranked top. That is how combining retrievers beats trusting any one.",
},
"docs/genai/rag/cache-augmented-generation.md": {
90: "The core contrast is memory versus lookup. **CAG** is like memorizing an entire textbook before an exam: when asked, you answer straight from your head with no page-flipping. **RAG** is bringing the textbook and looking up answers as you go. CAG is faster because it skips retrieval, but only works if the textbook fits in memory; if it is too big, you are stuck with RAG and its lookups. The trade-off is speed and simplicity versus the ability to handle a large, changing knowledge source.",
},
"docs/genai/rag/chunking-strategies.md": {
91: "The idea is to cut documents into pieces that keep meaning intact. Imagine highlighting an article for an open-book exam: highlight whole chapters and you carry noise; highlight single sentences and you lose context. **Chunking** picks the right size — usually a paragraph or section. **Overlap** re-highlights the last sentence of one chunk at the start of the next, so a thought is never cut in half. **Semantic chunking** goes further, using cosine similarity between sentences to detect topic shifts and place the cut exactly at the boundary.",
},
"docs/genai/rag/conversational-rag.md": {
109: "The point is to keep enough recent context so follow-ups make sense. Imagine joining a call late: someone says 'What about that company?' and you have no idea which one. **Short-term memory** is a notebook of the last few exchanges — enough to resolve 'What about Microsoft?' when the prior turn was about Google. Keep too few notes and you miss context; keep too many and the notebook fills with irrelevant chatter. The sweet spot is roughly 5–10 recent exchanges.",
},
"docs/genai/rag/domain-specific-rag.md": {
149: "The idea is to train the model to ignore misleading sources. Imagine studying with a stack of textbooks where only one has each answer and the rest are decoys. **RAFT** trains by always pairing one correct textbook (**oracle**) with several misleading ones (**distractors**). Across many practice questions, the model learns to tune out the decoys and focus on the right source, so it finds the needle even when real retrieval returns noisy results.",
},
"docs/genai/rag/embedding-models.md": {
43: "The training goal is to place similar meanings near each other in space. Imagine hanging pictures on a gallery wall: dog paintings close together, space paintings far apart. **Contrastive learning** shows the model pairs — 'this caption matches this photo' (pull close) and 'this caption does NOT match that photo' (push apart). The **temperature τ** is how picky the curator is — low temperature makes matches strict, high temperature relaxed. After training, every text and document has a wall position reflecting its meaning.",
},
"docs/genai/rag/federated-privacy-rag.md": {
107: "The idea is to hide individual documents by adding calibrated noise. Imagine writing your secret recipe on a card and locking it in a safe, but first sprinkling confetti on each word — just enough that a spy at the keyhole can't read exact ingredients, yet you still recognize the recipe. That is **differential privacy for embeddings**: you add carefully measured random noise (**σ**) to each embedding vector. The noise hides individual documents yet stays small enough that search still finds the right results. The **privacy budget ε** sets how much confetti — less means stronger privacy but fuzzier search.",
},
"docs/genai/rag/rag-evaluation.md": {
54: "The key idea is to verify each claim traces back to the sources. Imagine a student writing an essay with open-book notes. **Faithfulness** checks: of every sentence written, how many are actually backed by the notes? If 8 of 10 trace to the notes, faithfulness is 0.8; the other 2 are made up — that is **hallucination**. An NLI model acts as a strict teacher, checking each claim against the retrieved documents one by one.",
},
"docs/genai/rag/rag-fundamentals.md": {
72: "The core loop is pick-the-best-context, then use-it-well. Imagine answering trivia with a stack of reference books: first you **retrieve the best k books** (**P(d|x)**), then you **read them and write your answer** (**P(y|x,d)**). Answer quality depends on both — pick the wrong books and even a great writer fails; pick the right ones but can't use them and you still fail. RAG optimizes both the retrieval and the generation step together.",
},
"docs/genai/rag/reranking.md": {
77: "The idea is a cheap first pass plus a careful second pass. Imagine hiring: round one is a quick resume scan (bi-encoder) — fast but rough. Round two is a face-to-face interview (cross-encoder) comparing each candidate to the job in detail. You only interview the top 20 resumes, yet the final ranking is far better because the interview catches things the scan missed, like a sentence that *directly* answers a key need. **ColBERT** is a faster middle ground: it gives each question word its own best document match, then sums them — not as thorough as the full interview but much quicker.",
},
"docs/genai/rag/retrieval-strategies.md": {
58: "The idea is to fuse a keyword list and a meaning list by rank. Think of two librarians answering one question — one via keywords (BM25), the other via meaning (dense retrieval) — each returning a ranked list. **RRF** merges them, giving each document points by rank: #1 gets the most, #100 almost none, with the constant **k = 60** smoothing so #1 vs #2 isn't a huge jump. A document strong in *both* lists beats one top in just one — combining perspectives beats either alone.",
},
"docs/genai/rag/vector-databases.md": {
88: "The challenge is finding the nearest items without scanning everything. Imagine a million books and needing the 10 most relevant to a question. Checking each is too slow, so **ANN** is a shortcut that returns 'probably the best' in milliseconds using indexing tricks like **HNSW** (a multi-layer map of nearby books). **Recall@k** measures how many of the ANN's top picks match a perfect exhaustive search — 9 of 10 means recall 0.9, close enough for most uses and a thousand times faster.",
},
}
for f, r in repl.items():
    apply(f, r)
    print("applied", f)
