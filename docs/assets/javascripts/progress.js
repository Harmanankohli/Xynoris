/**
 * Progress Tracker for Xynoris
 * Stores completion state in localStorage, no backend required.
 */
(function () {
  "use strict";

  const STORAGE_KEY = "xynoris-progress";

  // Migrate from legacy key
  (function migrateOldKey() {
    try {
      const OLD_KEY = "epochzero-progress";
      const old = localStorage.getItem(OLD_KEY);
      if (old && !localStorage.getItem(STORAGE_KEY)) {
        localStorage.setItem(STORAGE_KEY, old);
        localStorage.removeItem(OLD_KEY);
      }
    } catch { /* localStorage unavailable */ }
  })();

  const CATEGORIES = {
    "math-foundations": {
      label: "Math Foundations",
      topics: [
        "linear-algebra/vectors-matrices",
        "linear-algebra/eigendecomposition",
        "linear-algebra/svd",
        "linear-algebra/matrix-calculus",
        "calculus/derivatives-gradients",
        "calculus/multivariable-calculus",
        "calculus/computational-graphs",
        "probability-statistics/probability-fundamentals",
        "probability-statistics/distributions",
        "probability-statistics/estimation-theory",
        "probability-statistics/hypothesis-testing",
        "probability-statistics/bayesian-inference",
        "probability-statistics/probability-puzzles",
        "information-theory/entropy-kl-divergence",
        "information-theory/information-theoretic-ml",
      ],
    },
    "ml-fundamentals": {
      label: "ML Fundamentals",
      topics: [
        "supervised-learning/linear-regression",
        "supervised-learning/logistic-regression",
        "supervised-learning/decision-trees-random-forests",
        "supervised-learning/svms",
        "supervised-learning/gradient-boosting",
        "supervised-learning/gradient-boosting-internals",
        "supervised-learning/naive-bayes",
        "unsupervised-learning/clustering",
        "unsupervised-learning/dimensionality-reduction",
        "unsupervised-learning/anomaly-detection",
        "evaluation-metrics/classification-metrics",
        "evaluation-metrics/regression-metrics",
        "evaluation-metrics/ranking-metrics",
        "evaluation-metrics/calibration",
        "feature-engineering/feature-selection",
        "feature-engineering/feature-transformation",
        "feature-engineering/handling-missing-data",
        "feature-engineering/encoding-categorical",
        "bias-variance-tradeoff",
        "regularization",
        "cross-validation",
        "hyperparameter-tuning",
        "probabilistic-foundations",
        "causal-inference/causal-inference-fundamentals",
        "causal-inference/uplift-modeling",
        "time-series-forecasting",
        "model-explainability",
        "privacy-preserving-ml",
        "active-learning-weak-supervision",
        "data-centric-ai/index",
        "data-centric-ai/data-quality-methodology",
        "data-centric-ai/data-flywheel-design",
        "data-centric-ai/error-taxonomy-debugging",
        "data-centric-ai/data-valuation-selection",
        "fairness-and-bias",
        "comparisons/index",
        "comparisons/boosting-vs-deep-learning",
        "comparisons/sql-vs-nosql-for-ml",
        "comparisons/batch-vs-online-learning",
      ],
    },
    "deep-learning": {
      label: "Deep Learning",
      topics: [
        "neural-network-basics/perceptrons-mlps",
        "neural-network-basics/activation-functions",
        "neural-network-basics/backpropagation",
        "neural-network-basics/loss-functions",
        "neural-network-basics/weight-initialization",
        "optimization/sgd-variants",
        "optimization/adam-and-beyond",
        "optimization/learning-rate-schedules",
        "optimization/batch-normalization",
        "architectures/cnns",
        "architectures/rnns-lstms-grus",
        "architectures/transformers",
        "architectures/attention-mechanisms",
        "architectures/graph-neural-networks",
        "architectures/autoencoders-vaes",
        "architectures/gans",
        "architectures/state-space-models",
        "training-practices/data-augmentation",
        "training-practices/dropout-regularization",
        "training-practices/transfer-learning",
        "training-practices/mixed-precision",
        "training-practices/distributed-training",
        "training-practices/knowledge-distillation",
        "training-practices/self-supervised-learning",
        "model-compression/index",
        "model-compression/pruning",
        "model-compression/quantization-pipeline",
        "model-compression/compression-aware-training",
        "model-compression/edge-deployment",
        "reinforcement-learning/index",
        "reinforcement-learning/rl-fundamentals",
        "reinforcement-learning/policy-gradient-methods",
        "reinforcement-learning/multi-armed-bandits",
        "debugging-dl-models",
      ],
    },
    "nlp": {
      label: "NLP",
      topics: [
        "text-preprocessing/tokenization",
        "text-preprocessing/embeddings",
        "text-preprocessing/subword-methods",
        "classical-tfidf-bow",
        "classical-named-entity-recognition",
        "classical-text-classification",
        "language-models/bert-family",
        "language-models/gpt-family",
        "language-models/t5-encoder-decoder",
        "language-models/scaling-laws",
        "fine-tuning/full-fine-tuning",
        "fine-tuning/lora-peft",
        "fine-tuning/instruction-tuning",
        "fine-tuning/rlhf-dpo",
        "evaluation/perplexity",
        "evaluation/bleu-rouge",
        "evaluation/llm-as-judge",
      ],
    },
    "genai": {
      label: "GenAI",
      topics: [
        "llm-internals/index",
        "llm-internals/tokenization-deep-dive",
        "llm-internals/positional-encodings",
        "llm-internals/attention-variants",
        "llm-internals/kv-cache",
        "llm-internals/decoding-strategies",
        "llm-internals/context-windows",
        "llm-internals/mixture-of-experts",
        "llm-internals/mechanistic-interpretability",
        "inference-optimization/index",
        "inference-optimization/quantization",
        "inference-optimization/model-parallelism",
        "inference-optimization/continuous-batching",
        "inference-optimization/speculative-decoding",
        "inference-optimization/disaggregated-serving",
        "inference-optimization/serving-frameworks",
        "inference-optimization/gpu-memory-management",
        "inference-optimization/cost-optimization",
        "pretraining/index",
        "pretraining/pretraining-objectives",
        "pretraining/data-curation",
        "pretraining/training-infrastructure",
        "pretraining/training-dynamics",
        "reasoning/index",
        "reasoning/test-time-compute",
        "reasoning/reasoning-rl",
        "reasoning/reasoning-distillation",
        "post-training/index",
        "post-training/post-training-pipeline",
        "post-training/preference-optimization-advanced",
        "post-training/model-merging",
        "multimodal/index",
        "multimodal/vision-language-models",
        "multimodal/diffusion-models",
        "multimodal/text-to-image",
        "multimodal/speech-audio",
        "multimodal/video-understanding",
        "multimodal/video-generation-world-models",
        "multimodal/vla-robotics-foundation-models",
        "multimodal/multimodal-rag",
        "rag/rag-fundamentals",
        "rag/chunking-strategies",
        "rag/embedding-models",
        "rag/vector-databases",
        "rag/retrieval-strategies",
        "rag/reranking",
        "rag/advanced-rag",
        "rag/agentic-rag",
        "rag/corrective-rag",
        "rag/conversational-rag",
        "rag/domain-specific-rag",
        "rag/cache-augmented-generation",
        "rag/streaming-real-time-rag",
        "rag/federated-privacy-rag",
        "rag/rag-evaluation",
        "structured-grounding/index",
        "structured-grounding/text-to-sql",
        "structured-grounding/knowledge-graph-grounding",
        "structured-grounding/api-as-retrieval",
        "structured-grounding/hybrid-retrieval-architectures",
        "comparisons/index",
        "comparisons/rag-vs-fine-tuning",
        "comparisons/open-vs-closed-models",
        "comparisons/agents-vs-pipelines",
        "prompt-engineering/prompting-techniques",
        "prompt-engineering/chain-of-thought",
        "prompt-engineering/few-shot-prompting",
        "prompt-engineering/prompt-security",
        "agentic-systems/tool-use",
        "agentic-systems/agent-architectures",
        "agentic-systems/multi-agent-orchestration",
        "agentic-systems/mcp-a2a-protocols",
        "agentic-systems/mcp-deep-dive",
        "agentic-systems/a2a-deep-dive",
        "agentic-systems/mcp-a2a-integration",
        "agentic-systems/memory-and-state",
        "agentic-systems/memory-architectures",
        "agentic-systems/memory-frameworks",
        "agentic-systems/computer-use-agents",
        "agentic-systems/coding-agents",
        "agentic-systems/reflection-patterns",
        "agentic-systems/human-in-the-loop",
        "agentic-systems/deterministic-workflows",
        "agentic-systems/agent-safety-guardrails",
        "production-patterns/index",
        "production-patterns/structured-output",
        "production-patterns/streaming-architecture",
        "production-patterns/llm-observability",
        "production-patterns/model-routing",
        "production-patterns/caching-strategies",
        "production-patterns/agentic-rag-production",
        "ai-engineering/index",
        "ai-engineering/llm-app-lifecycle",
        "ai-engineering/evaluation-driven-development",
        "ai-engineering/llmops-platforms",
        "ai-engineering/prompt-management",
        "ai-engineering/production-monitoring-observability",
        "synthetic-data/index",
        "synthetic-data/synthetic-data-generation",
        "synthetic-data/llm-data-labeling",
        "synthetic-data/self-improvement",
        "guardrails-safety/hallucination-detection",
        "guardrails-safety/content-filtering",
        "guardrails-safety/alignment-techniques",
        "guardrails-safety/red-teaming",
        "guardrails-safety/bias-fairness",
        "guardrails-safety/copyright-data-governance",
        "guardrails-safety/regulation-compliance",
        "security/index",
        "security/prompt-injection-deep-dive",
        "security/data-model-poisoning",
        "security/supply-chain-security",
        "security/output-handling-excessive-agency",
        "security/rag-vector-attacks",
        "security/llm-red-teaming",
        "security/security-architecture",
        "alignment/index",
        "alignment/rlhf-failure-modes",
        "alignment/scalable-oversight",
        "alignment/alignment-open-problems",
        "evaluation/llm-evaluation-frameworks",
        "evaluation/human-evaluation",
        "evaluation/benchmarks",
        "evaluation/agent-evaluation",
      ],
    },
    "ml-system-design": {
      label: "ML System Design",
      topics: [
        "design-framework",
        "ml-product-sense",
        "framework/index",
        "framework/requirements-and-scope",
        "framework/metrics-design",
        "framework/data-strategy",
        "framework/feature-engineering-at-scale",
        "framework/model-selection-and-training",
        "framework/serving-and-inference",
        "framework/evaluation-and-experimentation",
        "framework/monitoring-and-iteration",
        "framework/advanced-experimentation",
        "framework/ml-experimentation-deep-dive",
        "case-studies/recommendation-system",
        "case-studies/search-ranking",
        "case-studies/fraud-detection",
        "case-studies/content-moderation",
        "case-studies/ad-click-prediction",
        "case-studies/document-intelligence",
        "case-studies/chatbot-system",
        "case-studies/real-time-personalization",
        "recommendation-systems/index",
        "recommendation-systems/collaborative-filtering-at-scale",
        "recommendation-systems/content-based-recommendations",
        "recommendation-systems/two-tower-models",
        "recommendation-systems/multi-objective-ranking",
        "recommendation-systems/sequential-recommendations",
        "recommendation-systems/cold-start-strategies",
        "recommendation-systems/feed-ranking",
        "recommendation-systems/bandits-and-exploration",
        "search-and-ranking/index",
        "search-and-ranking/semantic-search",
        "search-and-ranking/learning-to-rank",
        "search-and-ranking/query-understanding",
        "search-and-ranking/hybrid-search",
        "search-and-ranking/search-relevance-evaluation",
        "search-and-ranking/autocomplete-and-suggestions",
        "ads-and-monetization/index",
        "ads-and-monetization/click-through-rate-prediction",
        "ads-and-monetization/conversion-prediction",
        "ads-and-monetization/bid-optimization",
        "ads-and-monetization/ad-auction-design",
        "ads-and-monetization/ad-relevance-and-quality",
        "trust-and-safety/index",
        "trust-and-safety/fraud-detection-deep-dive",
        "trust-and-safety/account-integrity",
        "trust-and-safety/content-moderation-at-scale",
        "trust-and-safety/spam-and-abuse-detection",
        "trust-and-safety/risk-scoring",
        "nlp-systems/index",
        "nlp-systems/entity-extraction-at-scale",
        "nlp-systems/sentiment-analysis-systems",
        "nlp-systems/text-classification-pipelines",
        "nlp-systems/machine-translation",
        "nlp-systems/summarization-systems",
        "computer-vision/index",
        "computer-vision/image-classification-at-scale",
        "computer-vision/object-detection-systems",
        "computer-vision/image-search-and-similarity",
        "computer-vision/ocr-and-document-processing",
        "computer-vision/video-analysis-pipelines",
        "forecasting-and-planning/index",
        "forecasting-and-planning/demand-forecasting",
        "forecasting-and-planning/supply-chain-optimization",
        "forecasting-and-planning/eta-prediction",
        "forecasting-and-planning/dynamic-pricing",
        "forecasting-and-planning/capacity-planning",
        "marketplace-and-matching/index",
        "marketplace-and-matching/two-sided-marketplace-matching",
        "marketplace-and-matching/job-matching-systems",
        "marketplace-and-matching/dating-and-social-matching",
        "marketplace-and-matching/marketplace-pricing-and-incentives",
        "health-and-science/index",
        "health-and-science/clinical-prediction-systems",
        "health-and-science/drug-discovery-ml",
        "health-and-science/medical-imaging-systems",
        "genai-case-studies/index",
        "genai-case-studies/rag-enterprise-search",
        "genai-case-studies/llm-gateway",
        "genai-case-studies/code-generation-system",
        "genai-case-studies/ai-agent-platform",
        "genai-case-studies/content-generation-pipeline",
        "genai-case-studies/voice-ai-assistant",
        "genai-case-studies/document-understanding",
        "genai-production-systems/index",
        "genai-production-systems/llm-evaluation-pipeline",
        "genai-production-systems/fine-tuning-platform",
        "genai-production-systems/guardrail-system",
        "genai-production-systems/multi-agent-orchestration-system",
        "genai-production-systems/agent-interoperability-platform",
        "genai-production-systems/semantic-data-pipeline",
        "genai-production-systems/conversational-ai-platform",
        "genai-production-systems/ai-powered-search-rewrite",
        "genai-production-systems/personalized-ai-assistant",
        "infrastructure/index",
        "infrastructure/feature-platforms",
        "infrastructure/experiment-platforms",
        "infrastructure/ml-platform-design",
        "infrastructure/training-pipelines",
        "infrastructure/model-management",
        "infrastructure/data-quality-systems",
        "infrastructure/online-offline-consistency",
        "infrastructure/embedding-infrastructure",
        "infrastructure/real-time-ml-systems",
        "infrastructure/gpu-infrastructure",
        "infrastructure/privacy-and-compliance",
        "infrastructure/edge-and-on-device-ml",
        "infrastructure/data-engineering-for-ml",
        "company-architectures/index",
        "company-architectures/netflix",
        "company-architectures/uber",
        "company-architectures/airbnb",
        "company-architectures/spotify",
        "company-architectures/doordash",
        "company-architectures/linkedin",
        "company-architectures/pinterest",
        "company-architectures/stripe",
        "comparisons/index",
        "comparisons/feature-store-comparison",
        "comparisons/serving-frameworks-comparison",
        "comparisons/vector-db-comparison",
        "mock-interviews/index",
        "mock-interviews/30-min-recommendation",
        "mock-interviews/30-min-fraud-detection",
        "mock-interviews/45-min-search-ranking",
        "mock-interviews/45-min-rag-system",
        "mock-interviews/30-min-feed-ranking",
        "mock-interviews/45-min-ai-agent",
        "data-engineering/data-pipelines",
        "data-engineering/feature-stores",
        "data-engineering/data-quality",
        "model-serving/serving-architectures",
        "model-serving/latency-optimization",
        "model-serving/ab-testing",
        "model-serving/model-monitoring",
        "mlops/experiment-tracking",
        "mlops/ci-cd-for-ml",
        "mlops/model-registry",
        "mlops/observability",
      ],
    },
    "coding": {
      label: "Coding",
      topics: [
        "python-for-ml/engineering-foundations",
        "python-for-ml/numpy-essentials",
        "python-for-ml/pandas-essentials",
        "python-for-ml/pytorch-essentials",
        "python-for-ml/scikit-learn-patterns",
        "implement-from-scratch/linear-regression",
        "implement-from-scratch/logistic-regression",
        "implement-from-scratch/decision-tree",
        "implement-from-scratch/kmeans",
        "implement-from-scratch/autograd-engine",
        "implement-from-scratch/neural-network",
        "implement-from-scratch/attention-mechanism",
        "implement-from-scratch/transformer-block",
        "implement-from-scratch/training-loop",
        "implement-from-scratch/pca",
        "implement-from-scratch/knn",
        "genai-from-scratch/index",
        "genai-from-scratch/bpe-tokenizer",
        "genai-from-scratch/kv-cache",
        "genai-from-scratch/sampling-strategies",
        "genai-from-scratch/beam-search",
        "genai-from-scratch/rope-encoding",
        "genai-from-scratch/lora-layer",
        "genai-from-scratch/vector-search",
        "genai-from-scratch/mcp-server",
        "genai-from-scratch/a2a-server",
        "genai-from-scratch/dpo-grpo-loss",
        "genai-from-scratch/contrastive-embeddings",
        "genai-from-scratch/speculative-decoding",
        "genai-from-scratch/diffusion-sampler",
        "genai-from-scratch/moe-router",
        "dsa-patterns/index",
        "dsa-patterns/arrays-and-hashing/index",
        "dsa-patterns/arrays-and-hashing/hash-map-patterns",
        "dsa-patterns/arrays-and-hashing/array-manipulation",
        "dsa-patterns/arrays-and-hashing/set-and-counting",
        "dsa-patterns/two-pointers/index",
        "dsa-patterns/two-pointers/opposite-direction",
        "dsa-patterns/two-pointers/trapping-rain-water",
        "dsa-patterns/sliding-window/index",
        "dsa-patterns/sliding-window/fixed-and-variable-window",
        "dsa-patterns/sliding-window/advanced-window",
        "dsa-patterns/stack/index",
        "dsa-patterns/stack/basic-stack",
        "dsa-patterns/stack/monotonic-stack",
        "dsa-patterns/binary-search/index",
        "dsa-patterns/binary-search/classic-binary-search",
        "dsa-patterns/binary-search/search-space-reduction",
        "dsa-patterns/linked-list/index",
        "dsa-patterns/linked-list/basic-operations",
        "dsa-patterns/linked-list/fast-slow-pointers",
        "dsa-patterns/linked-list/advanced-linked-list",
        "dsa-patterns/trees/index",
        "dsa-patterns/trees/tree-basics",
        "dsa-patterns/trees/bfs-patterns",
        "dsa-patterns/trees/bst-patterns",
        "dsa-patterns/trees/advanced-trees",
        "dsa-patterns/heap-priority-queue/index",
        "dsa-patterns/heap-priority-queue/top-k-patterns",
        "dsa-patterns/heap-priority-queue/advanced-heap",
        "dsa-patterns/backtracking/index",
        "dsa-patterns/backtracking/subsets-and-combinations",
        "dsa-patterns/backtracking/permutations-and-search",
        "dsa-patterns/tries/index",
        "dsa-patterns/tries/trie-patterns",
        "dsa-patterns/graphs/index",
        "dsa-patterns/graphs/grid-traversal",
        "dsa-patterns/graphs/graph-bfs-dfs",
        "dsa-patterns/graphs/topological-sort",
        "dsa-patterns/graphs/union-find",
        "dsa-patterns/advanced-graphs/index",
        "dsa-patterns/advanced-graphs/shortest-path",
        "dsa-patterns/advanced-graphs/mst-and-advanced",
        "dsa-patterns/dynamic-programming-1d/index",
        "dsa-patterns/dynamic-programming-1d/climbing-and-house-robber",
        "dsa-patterns/dynamic-programming-1d/string-dp",
        "dsa-patterns/dynamic-programming-1d/sequence-dp",
        "dsa-patterns/dynamic-programming-2d/index",
        "dsa-patterns/dynamic-programming-2d/grid-dp",
        "dsa-patterns/dynamic-programming-2d/two-sequence-dp",
        "dsa-patterns/dynamic-programming-2d/advanced-dp",
        "dsa-patterns/greedy/index",
        "dsa-patterns/greedy/array-greedy",
        "dsa-patterns/greedy/interval-and-string-greedy",
        "dsa-patterns/intervals/index",
        "dsa-patterns/intervals/interval-problems",
        "dsa-patterns/math-and-geometry/index",
        "dsa-patterns/math-and-geometry/math-problems",
        "dsa-patterns/bit-manipulation/index",
        "dsa-patterns/bit-manipulation/bit-problems",
        "dsa-patterns/cheat-sheet/pattern-cheat-sheet",
        "sql-for-ml/window-functions",
        "sql-for-ml/aggregation-patterns",
        "sql-for-ml/data-manipulation",
      ],
    },
    "research-practice": {
      label: "Research Practice",
      topics: [
        "reading-papers",
        "running-experiments",
        "research-project",
      ],
    },
    "behavioral": {
      label: "Behavioral",
      topics: [
        "star-method",
        "common-questions",
        "leadership-principles",
        "ml-specific-behavioral",
        "company-specific/google",
        "company-specific/meta",
        "company-specific/amazon",
        "company-specific/apple",
        "company-specific/microsoft",
        "company-specific/startups",
      ],
    },
    "company-guides": {
      label: "Company Guides",
      topics: [
        "google",
        "meta",
        "amazon",
        "apple",
        "microsoft",
        "netflix",
        "tiktok-bytedance",
        "nvidia",
        "openai",
        "anthropic",
        "deepmind",
        "xai",
        "mistral",
        "frontier-stealth-labs",
        "perplexity",
        "cursor",
        "character-ai",
        "elevenlabs",
        "sierra",
        "databricks",
        "scale-ai",
        "hugging-face",
        "cohere",
        "inference-providers",
        "media-genai",
        "ai-startups",
      ],
    },
    "career": {
      label: "Career",
      topics: [
        "resume-and-portfolio",
        "take-home-assignments",
        "offer-negotiation",
        "ai-native-interviews",
        "ai-tools-interview-strategy",
      ],
    },
    "mock-interviews": {
      label: "Mock Interviews",
      topics: [
        "ml-theory-rapid-fire",
        "genai-deep-dive-mock",
        "ml-fundamentals-walkthrough",
      ],
    },
  };

  // ── Storage helpers ──────────────────────────────────────────────────

  function loadProgress() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  }

  function saveProgress(data) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
    } catch {
      // localStorage full or blocked — fail silently
    }
  }

  // ── Public API (used by the dashboard page) ─────────────────────────

  window.ProgressTracker = {
    CATEGORIES,
    STORAGE_KEY,

    isCompleted(category, topic) {
      const progress = loadProgress();
      return !!(progress[category] && progress[category][topic]);
    },

    markComplete(category, topic) {
      const progress = loadProgress();
      if (!progress[category]) progress[category] = {};
      progress[category][topic] = Date.now();
      saveProgress(progress);
    },

    markIncomplete(category, topic) {
      const progress = loadProgress();
      if (progress[category]) {
        delete progress[category][topic];
      }
      saveProgress(progress);
    },

    toggle(category, topic) {
      if (this.isCompleted(category, topic)) {
        this.markIncomplete(category, topic);
        return false;
      }
      this.markComplete(category, topic);
      return true;
    },

    getCategoryStats(categoryKey) {
      const cat = CATEGORIES[categoryKey];
      if (!cat) return { completed: 0, total: 0, percent: 0 };
      const progress = loadProgress();
      const completed = cat.topics.filter(
        (t) => progress[categoryKey] && progress[categoryKey][t]
      ).length;
      return {
        completed,
        total: cat.topics.length,
        percent: cat.topics.length
          ? Math.round((completed / cat.topics.length) * 100)
          : 0,
      };
    },

    getOverallStats() {
      let totalCompleted = 0;
      let totalTopics = 0;
      for (const key of Object.keys(CATEGORIES)) {
        const s = this.getCategoryStats(key);
        totalCompleted += s.completed;
        totalTopics += s.total;
      }
      return {
        completed: totalCompleted,
        total: totalTopics,
        percent: totalTopics
          ? Math.round((totalCompleted / totalTopics) * 100)
          : 0,
      };
    },

    getRecentCompletions(limit) {
      const progress = loadProgress();
      const entries = [];
      for (const [cat, topics] of Object.entries(progress)) {
        if (!CATEGORIES[cat]) continue;
        for (const [topic, ts] of Object.entries(topics)) {
          entries.push({
            category: cat,
            categoryLabel: CATEGORIES[cat].label,
            topic,
            topicLabel: topic
              .split("/")
              .pop()
              .replace(/-/g, " ")
              .replace(/\b\w/g, (c) => c.toUpperCase()),
            timestamp: ts,
          });
        }
      }
      entries.sort((a, b) => b.timestamp - a.timestamp);
      return entries.slice(0, limit || 10);
    },

    resetProgress() {
      if (window.confirm("Reset all progress? This cannot be undone.")) {
        localStorage.removeItem(STORAGE_KEY);
        return true;
      }
      return false;
    },
  };

  // ── Topic page: inject checkbox ─────────────────────────────────────

  function detectCurrentTopic() {
    const path = window.location.pathname;
    // Match paths like /ml-fundamentals/supervised-learning/linear-regression/
    for (const [catKey, cat] of Object.entries(CATEGORIES)) {
      for (const topic of cat.topics) {
        const fullPath = `/${catKey}/${topic}/`;
        if (path.endsWith(fullPath) || path.includes(fullPath)) {
          return { category: catKey, topic };
        }
      }
    }
    return null;
  }

  function injectCheckbox(category, topic) {
    // Find the h1 heading
    const h1 = document.querySelector("article h1");
    if (!h1) return;

    const wrapper = document.createElement("div");
    wrapper.className = "progress-tracker-widget";

    const completed = window.ProgressTracker.isCompleted(category, topic);

    wrapper.innerHTML = `
      <label class="progress-tracker-label${completed ? " completed" : ""}">
        <input type="checkbox" class="progress-tracker-checkbox" ${completed ? "checked" : ""}>
        <span class="progress-tracker-text">${completed ? "Completed" : "Mark as complete"}</span>
      </label>
    `;

    const checkbox = wrapper.querySelector("input");
    const label = wrapper.querySelector("label");
    const text = wrapper.querySelector(".progress-tracker-text");

    checkbox.addEventListener("change", function () {
      const nowComplete = window.ProgressTracker.toggle(category, topic);
      label.classList.toggle("completed", nowComplete);
      text.textContent = nowComplete ? "Completed" : "Mark as complete";
    });

    h1.insertAdjacentElement("afterend", wrapper);
  }

  // ── Init ─────────────────────────────────────────────────────────────

  document.addEventListener("DOMContentLoaded", function () {
    const info = detectCurrentTopic();
    if (info) {
      injectCheckbox(info.category, info.topic);
    }
  });
})();
