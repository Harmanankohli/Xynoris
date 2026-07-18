---
title: "Data Curation for Pre-training"
tags:
  - genai
  - pretraining
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Data Curation for Pre-training

## TL;DR

Pre-training data quality often matters more than model architecture. Data curation is the pipeline that transforms raw web crawls into clean, diverse, deduplicated training corpora. The key stages: **web crawling** (Common Crawl, custom scrapes) → **deduplication** (exact hash, MinHash, SimHash) → **quality filtering** (heuristic rules, classifier-based) → **toxic content removal** → **data mixing** (domain ratios) → **contamination checks**. Landmark datasets: **The Pile**, **RedPajama**, **FineWeb**, **DCLM**, **Dolma**. Modern practice treats data curation as the highest-leverage investment — better data beats bigger models within a fixed compute budget.

## Intuition

Imagine training a student for an exam. You could give them every book in the library (more data), or you could curate a focused reading list of high-quality sources (better data). The curated student will outperform the one drowning in irrelevant material.

Raw web data is like the uncensored internet — full of duplicates, spam, boilerplate, low-quality text, and harmful content. A model trained on raw web data learns to reproduce all of these. Data curation is the editorial process: remove the noise, keep the signal, balance the domains. Chinchilla showed that data quantity has diminishing returns; modern research shows data *quality* is the real lever.

## How It Works

### Web Crawling

**Common Crawl** is the primary source for most open pre-training datasets. It's a nonprofit that continuously crawls the web and publishes monthly snapshots.

```mermaid
graph LR
    A["Common Crawl\n(WARC files)"] --> B["Text extraction\n(WET / trafilatura)"]
    B --> C["Language detection\n(fastText)"]
    C --> C2["Language filter"]
    C2 --> D["Deduplication"]
    D --> E["Quality filtering"]
    E --> F["Toxic removal"]
    F --> G["Final corpus"]
    style A fill:#e0f0ff
    style G fill:#d0ffd0

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Common Crawl pipeline details:**
- **WARC files**: Raw HTML responses with metadata (URL, fetch time, HTTP headers)
- **WET files**: Pre-extracted plain text (lower quality, loses structure)
- **Better approach**: Re-extract with `trafilatura` or `resiliparse` — preserves more clean text, handles JavaScript-rendered content better than WET

**Beyond Common Crawl:** GitHub (code), ArXiv (scientific papers), Wikipedia (high-quality reference text), books (Books3, Project Gutenberg), StackExchange (Q&A), specialized forums.

### Deduplication

Duplicates waste compute, bias the model toward repeated content, and can cause memorization. Three levels:

**1. Exact deduplication (URL / hash-based):**
```python
import hashlib

def exact_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

# Documents with identical hashes are dropped
seen = set()
for doc in corpus:
    h = exact_hash(doc)
    if h in seen:
        continue  # duplicate
    seen.add(h)
```

Fast but misses near-duplicates. Two documents differing by one character have completely different hashes.

**2. MinHash (near-duplicate detection):**
- Convert each document into a set of n-grams (typically word-level 5-grams)
- Compute multiple hash functions over the n-gram set, keeping the minimum hash per function — this produces a fixed-size *signature*
- Two documents whose signatures overlap in ≥80% of hash functions are considered near-duplicates
- **LSH (Locality-Sensitive Hashing)** makes this tractable: documents with similar signatures are bucketed together, so you only compare within buckets

**3. SimHash (fuzzy hashing):**
- Projects the document's feature vector into a fixed-size binary fingerprint
- Similar documents have fingerprints with small Hamming distance
- Faster than MinHash but less accurate for very short documents

**Deduplication scope:**
- **Within-document**: Remove repeated paragraphs (common in web pages with headers/footers)
- **Cross-document**: Remove documents that are near-copies of each other (news syndication, scraped content)
- **Benchmark contamination**: Remove test sets from training data (see below)

!!! info "Impact"
    Deduplication typically removes 30-50% of web-crawled data. The Pile reports ~10% duplicate removal; FineWeb reports ~30%. The resulting corpus is smaller but higher quality per token.

### Quality Filtering

**Heuristic filters** (rule-based, fast):
- Remove documents with too few words (< 50 words) or too many repeated lines
- Remove pages with high "bad word" density (spam indicators)
- Remove documents where the ratio of special characters to alphanumeric is too high
- Remove boilerplate: "cookie policy", "terms of service", "click here to subscribe"
- **Perplexity filtering**: Use a small language model (e.g., KenLM) to score documents. Very low perplexity = repetitive boilerplate. Very high perplexity = garbled text. Keep the middle range.

**Classifier-based filtering** (more expensive, higher quality):
- Train a fastText or small Transformer classifier on "high quality" vs "low quality" examples
- **High quality anchors**: Wikipedia, books, curated reference text
- **Low quality**: random web pages, content farms, auto-generated text
- DCLM showed that a single quality classifier trained on OpenHermes (high-quality instruction data) as the positive class dramatically improves downstream performance

### Toxic Content Removal

- **Keyword blocklists**: Remove documents containing known toxic terms. Simple but high false-positive rate.
- **Classifier-based**: Train a toxicity classifier (e.g., Jigsaw Perspective API, custom models) and remove documents above a threshold.
- **n-gram blocklist**: Block specific harmful phrases rather than entire documents.
- **NSFW filters**: Remove adult content using URL blocklists and image classifiers (for multimodal datasets).

!!! warning "Trade-off"
    Aggressive toxicity filtering can remove legitimate discussions of sensitive topics (medical, historical, social justice). Most pipelines use a moderate threshold and accept some residual toxicity rather than over-filtering.

### Data Mixing Ratios

The proportion of different domains in the training data strongly affects capabilities.

| Domain | Typical % | Effect of Increasing |
|--------|----------|---------------------|
| Web text | 60-80% | General language ability |
| Code (GitHub) | 5-15% | Reasoning, structured thinking |
| Books | 3-8% | Long-form coherence, knowledge |
| Wikipedia | 2-5% | Factual knowledge |
| Academic (ArXiv) | 1-3% | Scientific reasoning |
| Math | 1-3% | Mathematical reasoning |
| Multilingual | 5-20% | Cross-lingual transfer |

!!! tip "Key Insight"
    Adding code data improves not just coding ability but *general reasoning*. Models trained with code (LLaMA, GPT-4) consistently outperform code-free models on logic and math benchmarks. The structured nature of code appears to teach systematic thinking.

### Key Datasets

| Dataset | Size | Source | Key Feature |
|---------|------|--------|-------------|
| **The Pile** (2020) | 825 GB | 22 diverse sources | Curated mix, used by GPT-NeoX, Pythia |
| **RedPajama v1** (2023) | ~1.2T tokens | LLaMA recipe reproduction | Open replication of LLaMA's training data |
| **RedPajama v2** (2023) | ~30T tokens | Raw + quality signals | Provides quality scores, lets users filter |
| **FineWeb** (2024) | ~15T tokens | Common Crawl (96 snapshots) | Classifier + heuristic filtering, state-of-the-art web corpus |
| **FineWeb-Edu** (2024) | ~1.3T tokens | FineWeb subset | Filtered for educational content via classifier |
| **DCLM** (2024) | ~4T tokens | Common Crawl | Best practices for quality classifier filtering |
| **Dolma** (2024) | ~3T tokens | Multiple sources | Built for OLMo, fully open pipeline |
| **CulturaX** (2023) | ~6.3T tokens | Multilingual web | 167 languages, deduplicated |

### Data Contamination

Test set contamination occurs when benchmark questions (or near-duplicates) appear in the training data. This inflates benchmark scores without reflecting true capability.

**Detection methods:**
- **n-gram overlap**: Check if 13-grams from the test set appear in training data (GPT-4 technical report approach)
- **MinHash-based**: Flag training documents that are near-duplicates of test examples
- **Perplexity-based**: Contaminated documents have suspiciously low perplexity on the test distribution

**Mitigation:**
- Remove exact and near-duplicate test examples from training data
- Use canary strings (unique inserted phrases) to detect memorization
- Report results on both contaminated and decontaminated subsets

### Domain-Specific Pre-training

Starting from a general-purpose model and continuing pre-training on domain-specific data:

| Domain | Base Model | Continued Pre-training Data | Examples |
|--------|-----------|---------------------------|----------|
| Biomedical | LLaMA | PubMed, MIMIC, clinical notes | Med-PaLM, BioMistral |
| Finance | LLaMA | SEC filings, financial news | FinGPT, BloombergGPT |
| Code | LLaMA | GitHub, StackOverflow | Code Llama, DeepSeek-Coder |
| Legal | LLaMA | Case law, contracts, statutes | SaulLM, LegalBERT |
| Math | LLaMA | ArXiv math, MathPile | Llemma, Minerva |

**Key technique — replay mixing:** When doing domain-specific continued pre-training, mix in ~5-10% general data to prevent catastrophic forgetting of general capabilities.

### Multilingual Data

- **Data availability is heavily skewed**: English dominates web crawls (~60%+ of Common Crawl). Low-resource languages (Yoruba, Quechua) have minimal representation.
- **Upsampling**: Increase the proportion of low-resource languages beyond their natural occurrence. LLaMA 3 used a multilingual upsampling strategy.
- **Cross-lingual transfer**: Training on multiple languages enables zero-shot transfer — the model can answer questions in languages it saw less of during training.
- **Quality per language**: Non-English web data often has more noise (machine-translated content, code-switching). Language-specific quality filters are important.

### Licensing

- **Web data**: Legally gray. Common Crawl respects robots.txt but doesn't verify content licenses. Ongoing lawsuits (NYT vs OpenAI) challenge fair use.
- **Explicit open data**: Wikipedia (CC-BY-SA), ArXiv (varies), Project Gutenberg (public domain), StackExchange (CC-BY-SA).
- **Licensed data**: Books3 (controversial — pirated books used by Meta, Bloomberg), news corpora (AP, Reuters licensing deals).
- **Best practice**: Track provenance for every source, maintain a data manifest, prefer openly licensed sources when available.

## Key Equations

**MinHash Jaccard similarity estimate:**

$$\hat{J}(A, B) = \frac{1}{k} \sum_{i=1}^{k} \mathbb{1}[h_i(A) = h_i(B)]$$

<!-- eli5-skip: explained in prose above -->

where $h_i$ is the $i$-th hash function applied to the n-gram sets $A$ and $B$, and $k$ is the number of hash functions (typically 128-256).

???+ eli5 "🧸 Explain Like I'm 5"
    Comparing every word of two documents takes too long at web scale. MinHash uses random fingerprints instead. Run many different hash functions over each document's word n-grams (overlapping word sequences). Each hash function picks one "representative" n-gram from the document — like flagging one random sentence with a highlighter. Compare those fingerprints: if 100 out of 128 fingerprints match between two documents, they're probably about 78% the same content. Far faster than full comparison, and accurate enough for deduplication. At 15 trillion tokens, this matters — you'd otherwise spend more time comparing documents than training.

**Perplexity filtering threshold:**

$$\text{keep}(d) = \tau_{\text{low}} < \text{PPL}(d) < \tau_{\text{high}}$$

<!-- eli5-skip: notation restatement -->

Perplexity is computed using a reference language model like KenLM.

$$\text{PPL}(d) = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log P_{\text{KenLM}}(w_i \mid w_{<i})\right)$$

<!-- eli5-skip: explained in prose above -->

Documents with extreme perplexity (too low = boilerplate, too high = garbage) are filtered out.

???+ eli5 "🧸 Explain Like I'm 5"
    Perplexity measures how surprised a small language model is by a document. Play a guessing game: read each word and predict the next. "Terms of Service may not be modified" is easy — low surprise, low perplexity. "quantum banana bicycle cortex" is bewildering — high surprise, high perplexity. Average the surprise across the whole document and you get its perplexity score. Quality documents land in a middle band: coherent enough to be well-written (low surprise), but not so formulaic they're boilerplate (not zero surprise). Discard the extremes: garbage and legal filler alike.

**Domain mixing — temperature-based sampling:**

$$p_d = \frac{n_d^{1/T}}{\sum_{d'} n_{d'}^{1/T}}$$

<!-- eli5-skip: explained in prose above -->

where $n_d$ is the number of tokens in domain $d$ and $T$ is a temperature parameter. $T=1$ uses natural proportions; $T \to \infty$ gives uniform distribution across domains. LLaMA uses $T \approx 0.7$ to balance domains.

???+ eli5 "🧸 Explain Like I'm 5"
    Web crawl text is a mountain; math and code are tiny plates. If you sample in natural proportions, the model sees almost no math or code — the web text overwhelms everything. Temperature-based domain mixing fixes this: raise the probability of small domains beyond their natural share. At temperature 0.7 (LLaMA's setting), small domains like math get meaningfully upsampled without drowning out the web text entirely. Temperature 1.0 = natural proportions; temperature approaching infinity = completely equal sampling regardless of domain size. The right temperature is a hyperparameter tuned based on what capabilities you want the model to have.

## Code Implementation

### MinHash Deduplication

```python
from datasketch import MinHash, MinHashLSH
import re

def get_shingles(text: str, k: int = 5) -> set:
    """Extract word-level k-grams."""
    words = re.findall(r'\w+', text.lower())
    return set(tuple(words[i:i+k]) for i in range(len(words) - k + 1))

def minhash_dedup(documents: list[str], threshold: float = 0.8) -> list[int]:
    """Return indices of non-duplicate documents."""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    keep = []

    for idx, doc in enumerate(documents):
        m = MinHash(num_perm=128)
        for shingle in get_shingles(doc):
            m.update(" ".join(shingle).encode("utf-8"))

        # Check for duplicates
        results = lsh.query(m)
        if not results:  # no near-duplicate found
            lsh.insert(f"doc_{idx}", m)
            keep.append(idx)

    return keep
```

### Quality Filtering with KenLM

```python
import kenlm
import math

def perplexity_filter(documents, model_path, low=10, high=1000):
    """Filter documents by KenLM perplexity."""
    model = kenlm.Model(model_path)
    kept = []

    for doc in documents:
        # Compute log-likelihood per token
        total_words = len(doc.split())
        if total_words < 10:
            continue

        ll = 0
        for word in doc.split():
            ll += model.score(word, bos=False, eos=False)

        ppl = math.exp(-ll / total_words)

        if low < ppl < high:
            kept.append(doc)

    return kept
```

### Temperature-Based Domain Mixing

```python
import random

def sample_domain(domain_sizes: dict[str, int], temperature: float = 0.7) -> str:
    """Sample a domain using temperature-based reweighting."""
    domains = list(domain_sizes.keys())
    counts = [domain_sizes[d] ** (1.0 / temperature) for d in domains]
    total = sum(counts)
    probs = [c / total for c in counts]
    return random.choices(domains, weights=probs, k=1)[0]

# Example
sizes = {"web": 1_000_000_000, "code": 100_000_000, "books": 50_000_000, "wiki": 20_000_000}
# With T=0.7, code gets proportionally more samples than its natural share
```

## Interview Angle

- **"Why does data quality matter more than model size?"** — Chinchilla showed diminishing returns from scaling parameters without scaling data. DCLM and FineWeb showed that a smaller model trained on curated data can match a larger model trained on raw web data. Data is the bottleneck, not architecture.
- **"How do you detect and handle data contamination?"** — n-gram overlap between training data and test sets, MinHash near-duplicate detection, and perplexity-based checks. Contamination inflates benchmark scores and is a serious concern for evaluation integrity.
- **"What's the difference between FineWeb and FineWeb-Edu?"** — FineWeb-Edu is a subset of FineWeb filtered by a classifier trained to identify educational content. It produces models with stronger knowledge and reasoning, but with less coverage of casual/informal web text.
- **"Why does code data help general reasoning?"** — Code requires precise logical structure, explicit variable dependencies, and step-by-step execution. These properties transfer to chain-of-thought reasoning and mathematical problem-solving.

## Common Follow-Up Questions

- **Q: How much pre-training data is enough?**
  A: Chinchilla's scaling laws suggest ~20 tokens per parameter is compute-optimal (70B model → ~1.4T tokens). But recent models (LLaMA 3, DeepSeek) train far beyond this (15T+ tokens for 8B models) because over-training reduces inference cost — a smaller model with more training data is cheaper to serve.

- **Q: What is the "data wall" concern?**
  A: High-quality text data on the internet is finite (~10-15T tokens of English). Some researchers argue we'll exhaust it within a few years. Mitigations: synthetic data generation, multimodal data, data augmentation, and better filtering of existing data.

- **Q: How do you handle multilingual data imbalance?**
  A: Temperature-based upsampling of low-resource languages, cross-lingual transfer from high-resource languages, and language-specific quality filters. Most models cap non-English data at 20-30% to maintain English performance.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Using WET files instead of re-extracting from WARC. Common Crawl's pre-extracted text (WET) loses significant content. Tools like `trafilatura` extract 20-30% more clean text.
    - **Mistake:** Deduplicating only by URL. Many different URLs serve identical or near-identical content (mirrors, syndication). Always combine URL-based with content-based (MinHash) deduplication.
    - **Mistake:** Applying the same quality threshold across languages. A perplexity filter trained on English will incorrectly filter low-resource languages. Use per-language thresholds or language-specific models.
    - **Mistake:** Ignoring data contamination until after training. Contamination checks should happen *before* training starts. Removing test sets post-hoc is possible but expensive and undermines confidence in results.
    - **Mistake:** Over-filtering toxicity. Aggressive filters remove legitimate medical, historical, and social content. Aim for moderation, not sterilization.

## Connections

- **→ [Pre-training Objectives](pretraining-objectives.md)**: The objective determines how data is consumed. CLM uses every token; MLM samples 15%; FIM transforms code examples. Data format must match the objective.
- **→ [Training Dynamics](training-dynamics.md)**: Data quality affects loss curves. High-quality data produces smooth, predictable loss decreases. Data issues (duplicates, corrupted text) cause loss spikes and training instability.
- **→ [Scaling Laws](training-dynamics.md)**: Scaling laws assume a fixed data distribution. Better data effectively shifts the scaling curve — you need fewer tokens to reach the same loss.
- **→ [Alignment Techniques](../guardrails-safety/alignment-techniques.md)**: Pre-training data composition affects the model's values and biases. Instruction tuning and RLHF can redirect but not fully override pre-training data tendencies.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does MinHash use LSH (Locality-Sensitive Hashing) instead of comparing all document pairs directly?", "options": ["LSH produces more accurate Jaccard estimates than direct comparison", "LSH buckets similar signatures together so you only compare within buckets, making it tractable at scale", "LSH eliminates the need for n-gram shingling", "LSH guarantees zero false positives in duplicate detection"], "correct": 1, "explanation": "Comparing all O(n²) document pairs is infeasible for billions of documents. LSH hashes similar MinHash signatures into the same buckets with high probability, so you only compare documents within the same bucket. This reduces the comparison space dramatically while accepting a small false-negative rate."}, {"question": "In perplexity-based quality filtering, why are documents with very LOW perplexity also filtered out?", "options": ["Low perplexity indicates the document is in a foreign language", "Low perplexity indicates repetitive boilerplate text that provides little training signal", "Low perplexity means the document was generated by an AI model", "Low perplexity indicates the KenLM model is overfitting to that document"], "correct": 1, "explanation": "A small language model assigns very low perplexity to highly predictable, repetitive text — things like cookie policies, terms of service, and navigation menus. These documents are linguistically valid but offer minimal learning signal. The filter keeps the middle range where text is coherent but information-rich."}, {"question": "What is the key insight from DCLM regarding quality classifier training data?", "options": ["Using web crawl metadata as features outperforms text-based classifiers", "A single quality classifier trained on OpenHermes (high-quality instruction data) as the positive class dramatically improves downstream performance", "Quality classifiers must be trained on domain-specific data for each language separately", "Classifier-based filtering is only effective for English text and fails on multilingual data"], "correct": 1, "explanation": "DCLM showed that you don&#39;t need complex multi-signal filtering pipelines. A simple binary classifier trained with high-quality instruction data (OpenHermes) as the positive class and random web pages as the negative class produces state-of-the-art filtered corpora. The quality of the positive anchor matters more than classifier architecture."}, {"question": "Why does adding code data to pre-training improve general reasoning benchmarks, not just coding tasks?", "options": ["Code data contains more factual knowledge than web text", "Code requires precise logical structure, explicit variable dependencies, and step-by-step execution that transfer to chain-of-thought reasoning", "Code is always higher quality than web text because it is curated by developers", "Code data increases vocabulary size which directly improves reasoning capability"], "correct": 1, "explanation": "Code demands strict logical structure: variables must be defined before use, control flow must be explicit, and functions must compose correctly. These structural properties train the model in systematic thinking that transfers to mathematical reasoning and chain-of-thought problem-solving, as demonstrated by LLaMA and GPT-4."}, {"question": "In temperature-based domain sampling, what happens as the temperature parameter T approaches infinity?", "options": ["All sampling concentrates on the largest domain", "Sampling approaches uniform distribution across all domains regardless of size", "The sampling becomes identical to natural proportions", "Smaller domains receive zero samples"], "correct": 1, "explanation": "The formula p_d = n_d^(1/T) / sum(n_d&#39;^(1/T)) means that as T → ∞, the exponent 1/T → 0, so every domain&#39;s weight approaches 1. This gives uniform sampling across domains. Conversely, T=1 preserves natural proportions, and T < 1 amplifies differences, over-sampling larger domains. LLaMA uses T ≈ 0.7 to boost smaller domains like code and math."}]'></div>

<div class="flashcard-deck" data-deck-id="data-curation" data-cards='[
  {"front": "Why does MinHash use LSH instead of comparing all document pairs?", "back": "Comparing all O(n^2) pairs is infeasible for billions of documents. LSH buckets similar signatures together so you only compare within buckets."},
  {"front": "Why are very low-perplexity documents also filtered out?", "back": "Low perplexity indicates repetitive boilerplate text (cookie policies, nav menus) that is predictable but provides little training signal. Keep the coherent, information-rich middle range."},
  {"front": "What is the key insight from DCLM regarding quality classifier training?", "back": "A single binary classifier trained with high-quality instruction data (OpenHermes) as positive and random web pages as negative produces state-of-the-art filtered corpora."},
  {"front": "Why does adding code data improve general reasoning benchmarks?", "back": "Code requires precise logical structure and step-by-step execution. These structural properties train systematic thinking that transfers to math reasoning and chain-of-thought."},
  {"front": "What happens as temperature T approaches infinity in domain sampling?", "back": "Sampling approaches uniform distribution across all domains regardless of size. T=1 preserves natural proportions. LLaMA uses T=0.7 to boost smaller domains like code and math."},
  {"front": "What is the difference between deduplication at the document vs paragraph level?", "back": "Document-level removes exact duplicates. Paragraph-level removes near-duplicate passages within documents, which is more fine-grained but computationally expensive."}
]'></div>

