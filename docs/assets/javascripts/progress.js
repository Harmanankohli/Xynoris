/**
 * Progress Tracker for ML Interview Forge
 * Stores completion state in localStorage, no backend required.
 */
(function () {
  "use strict";

  const STORAGE_KEY = "ml-interview-forge-progress";

  const CATEGORIES = {
    "ml-fundamentals": {
      label: "ML Fundamentals",
      topics: [
        "supervised-learning/linear-regression",
        "supervised-learning/logistic-regression",
        "supervised-learning/decision-trees-random-forests",
        "supervised-learning/svms",
        "supervised-learning/gradient-boosting",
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
        "training-practices/data-augmentation",
        "training-practices/dropout-regularization",
        "training-practices/transfer-learning",
        "training-practices/mixed-precision",
        "training-practices/distributed-training",
        "debugging-dl-models",
      ],
    },
    nlp: {
      label: "NLP",
      topics: [
        "text-preprocessing/tokenization",
        "text-preprocessing/embeddings",
        "text-preprocessing/subword-methods",
        "classical-nlp/tfidf-bow",
        "classical-nlp/named-entity-recognition",
        "classical-nlp/text-classification",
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
    genai: {
      label: "GenAI",
      topics: [
        "rag/rag-fundamentals",
        "rag/chunking-strategies",
        "rag/embedding-models",
        "rag/vector-databases",
        "rag/retrieval-strategies",
        "rag/reranking",
        "rag/advanced-rag",
        "prompt-engineering/prompting-techniques",
        "prompt-engineering/chain-of-thought",
        "prompt-engineering/few-shot-prompting",
        "prompt-engineering/prompt-security",
        "agentic-systems/tool-use",
        "agentic-systems/agent-architectures",
        "agentic-systems/multi-agent-orchestration",
        "agentic-systems/mcp-a2a-protocols",
        "agentic-systems/memory-and-state",
        "guardrails-safety/hallucination-detection",
        "guardrails-safety/content-filtering",
        "guardrails-safety/alignment-techniques",
        "evaluation/llm-evaluation-frameworks",
        "evaluation/human-evaluation",
        "evaluation/benchmarks",
      ],
    },
    "ml-system-design": {
      label: "ML System Design",
      topics: [
        "design-framework",
        "case-studies/recommendation-system",
        "case-studies/search-ranking",
        "case-studies/fraud-detection",
        "case-studies/content-moderation",
        "case-studies/ad-click-prediction",
        "case-studies/document-intelligence",
        "case-studies/chatbot-system",
        "case-studies/real-time-personalization",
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
    coding: {
      label: "Coding",
      topics: [
        "python-for-ml/numpy-essentials",
        "python-for-ml/pandas-essentials",
        "python-for-ml/pytorch-essentials",
        "python-for-ml/scikit-learn-patterns",
        "implement-from-scratch/linear-regression",
        "implement-from-scratch/logistic-regression",
        "implement-from-scratch/decision-tree",
        "implement-from-scratch/kmeans",
        "implement-from-scratch/neural-network",
        "implement-from-scratch/attention-mechanism",
        "implement-from-scratch/transformer-block",
        "implement-from-scratch/training-loop",
        "dsa-for-ml/arrays-strings",
        "dsa-for-ml/trees-graphs",
        "dsa-for-ml/dynamic-programming",
        "dsa-for-ml/sorting-searching",
        "dsa-for-ml/common-patterns",
        "sql-for-ml/window-functions",
        "sql-for-ml/aggregation-patterns",
        "sql-for-ml/data-manipulation",
      ],
    },
    behavioral: {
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
