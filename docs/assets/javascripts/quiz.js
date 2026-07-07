/**
 * Quiz Widget for MkDocs Material
 *
 * A self-contained, accessible quiz component that reads questions from a
 * data-questions attribute on a div element. Supports multiple-choice questions
 * with feedback, explanations, and localStorage-backed score tracking.
 *
 * Usage in Markdown:
 *   <div class="quiz" data-questions='[{"question":"...","options":["A","B","C","D"],"correct":2,"explanation":"..."}]'></div>
 *   <script src="../assets/javascripts/quiz.js"></script>
 */

(function () {
  "use strict";

  // ── Helpers ────────────────────────────────────────────────────────────────

  /**
   * Generate a stable quiz ID from the container's position in the page.
   * Used as the localStorage key for persistent score tracking.
   */
  function generateQuizId(container) {
    var allQuizzes = document.querySelectorAll(".quiz");
    var index = Array.prototype.indexOf.call(allQuizzes, container);
    var pageKey = location.pathname.replace(/\/$/, "").split("/").pop() || "home";
    return "quiz_" + pageKey + "_" + index;
  }

  /**
   * Escape HTML entities to prevent XSS when rendering user-provided text.
   */
  function escapeHtml(str) {
    var div = document.createElement("div");
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
  }

  // ── Storage ────────────────────────────────────────────────────────────────

  var STORAGE_PREFIX = "mkquiz_";

  function loadProgress(quizId) {
    try {
      var raw = localStorage.getItem(STORAGE_PREFIX + quizId);
      return raw ? JSON.parse(raw) : null;
    } catch (e) {
      return null;
    }
  }

  function saveProgress(quizId, data) {
    try {
      localStorage.setItem(STORAGE_PREFIX + quizId, JSON.stringify(data));
    } catch (e) {
      // Storage full or unavailable — silently continue.
    }
  }

  function clearProgress(quizId) {
    try {
      localStorage.removeItem(STORAGE_PREFIX + quizId);
    } catch (e) {
      // Ignore.
    }
  }

  // ── Rendering ──────────────────────────────────────────────────────────────

  /**
   * Build the full quiz UI inside the given container element.
   *
   * @param {HTMLElement} container - The `.quiz` div.
   * @param {Array} questions - Parsed question objects.
   */
  function buildQuiz(container, questions) {
    var quizId = generateQuizId(container);
    var saved = loadProgress(quizId);

    // Persistent state for the current attempt.
    var state = {
      currentIndex: 0,
      answers: new Array(questions.length).fill(null),
      score: 0,
      finished: false,
    };

    // Restore in-progress answers so partial progress survives page reload.
    // Never auto-restore a finished quiz (would show all answers before user interaction).
    if (saved && !saved.finished && saved.answers) {
      state.currentIndex = saved.currentIndex || 0;
      for (var i = 0; i < state.answers.length && i < saved.answers.length; i++) {
        if (saved.answers[i] !== null) {
          state.answers[i] = saved.answers[i];
          if (saved.answers[i] === questions[i].correct) {
            state.score++;
          }
        }
      }
    }

    // ── DOM scaffold ──

    container.innerHTML = "";
    container.setAttribute("role", "form");
    container.setAttribute("aria-label", "Knowledge Check Quiz");

    // Progress bar
    var progressWrap = document.createElement("div");
    progressWrap.className = "quiz-progress";
    progressWrap.setAttribute("role", "progressbar");
    progressWrap.setAttribute("aria-valuemin", "0");
    progressWrap.setAttribute("aria-valuemax", String(questions.length));
    progressWrap.setAttribute("aria-valuenow", "0");
    progressWrap.setAttribute("aria-label", "Quiz progress");

    var progressBar = document.createElement("div");
    progressBar.className = "quiz-progress-bar";
    progressWrap.appendChild(progressBar);
    container.appendChild(progressWrap);

    // Progress text
    var progressText = document.createElement("div");
    progressText.className = "quiz-progress-text";
    progressText.setAttribute("aria-live", "polite");
    container.appendChild(progressText);

    // Question area
    var questionArea = document.createElement("div");
    questionArea.className = "quiz-question-area";
    questionArea.setAttribute("aria-live", "polite");
    container.appendChild(questionArea);

    // Feedback area (below options, above navigation)
    var feedbackArea = document.createElement("div");
    feedbackArea.className = "quiz-feedback";
    feedbackArea.setAttribute("aria-live", "assertive");
    feedbackArea.setAttribute("tabindex", "-1");
    container.appendChild(feedbackArea);

    // Navigation
    var nav = document.createElement("div");
    nav.className = "quiz-nav";

    var prevBtn = document.createElement("button");
    prevBtn.type = "button";
    prevBtn.className = "quiz-btn quiz-btn-prev";
    prevBtn.textContent = "Previous";
    prevBtn.setAttribute("aria-label", "Previous question");
    prevBtn.disabled = true;
    nav.appendChild(prevBtn);

    var nextBtn = document.createElement("button");
    nextBtn.type = "button";
    nextBtn.className = "quiz-btn quiz-btn-next";
    nextBtn.textContent = "Next";
    nextBtn.setAttribute("aria-label", "Next question");
    nav.appendChild(nextBtn);

    container.appendChild(nav);

    // Results area (hidden until finished)
    var resultsArea = document.createElement("div");
    resultsArea.className = "quiz-results";
    resultsArea.hidden = true;
    resultsArea.setAttribute("aria-live", "polite");
    container.appendChild(resultsArea);

    // ── Render logic ──

    function updateProgress() {
      var answered = state.answers.filter(function (a) { return a !== null; }).length;
      var pct = (answered / questions.length) * 100;
      progressBar.style.width = pct + "%";
      progressWrap.setAttribute("aria-valuenow", String(answered));
      progressText.textContent = "Question " + (state.currentIndex + 1) +
        " of " + questions.length + " — " + answered + " answered";
    }

    function renderQuestion() {
      var q = questions[state.currentIndex];
      var selected = state.answers[state.currentIndex];

      questionArea.innerHTML = "";

      // Question text
      var heading = document.createElement("h3");
      heading.className = "quiz-question-text";
      heading.id = "quiz-q-" + quizId + "-" + state.currentIndex;
      heading.textContent = q.question;
      questionArea.appendChild(heading);

      // Options list
      var fieldset = document.createElement("fieldset");
      fieldset.className = "quiz-options";
      fieldset.setAttribute("aria-labelledby", heading.id);
      fieldset.setAttribute("aria-required", "true");

      var legend = document.createElement("legend");
      legend.className = "sr-only";
      legend.textContent = "Answer options";
      fieldset.appendChild(legend);

      q.options.forEach(function (optText, i) {
        var label = document.createElement("label");
        label.className = "quiz-option";
        if (selected === i) {
          label.classList.add("selected");
        }
        if (selected !== null) {
          // After answering, highlight correct / incorrect.
          if (i === q.correct) {
            label.classList.add("correct");
          } else if (i === selected && selected !== q.correct) {
            label.classList.add("incorrect");
          }
          label.classList.add("disabled");
        }

        var input = document.createElement("input");
        input.type = "radio";
        input.name = "quiz_" + quizId + "_q" + state.currentIndex;
        input.value = String(i);
        input.disabled = selected !== null;
        input.setAttribute("aria-label", optText);
        if (selected === i) {
          input.checked = true;
        }

        var span = document.createElement("span");
        span.className = "quiz-option-text";
        span.textContent = optText;

        label.appendChild(input);
        label.appendChild(span);

        // Click handler — only fire once per question.
        if (selected === null) {
          input.addEventListener("change", function () {
            handleAnswer(i);
          });
        }

        fieldset.appendChild(label);
      });

      questionArea.appendChild(fieldset);

      // Feedback
      feedbackArea.innerHTML = "";
      if (selected !== null) {
        var feedbackId = "quiz-fb-" + quizId + "-" + state.currentIndex;
        showFeedback(selected === q.correct, q.explanation, feedbackId);
        fieldset.setAttribute("aria-describedby", feedbackId);
      }

      // Navigation state
      prevBtn.disabled = state.currentIndex === 0;
      if (state.currentIndex === questions.length - 1) {
        nextBtn.textContent = selected !== null ? "See Results" : "Next";
      } else {
        nextBtn.textContent = "Next";
      }
    }

    function showFeedback(isCorrect, explanation, feedbackId) {
      feedbackArea.innerHTML = "";

      var wrapper = document.createElement("div");
      wrapper.className = "quiz-feedback-inner " +
        (isCorrect ? "quiz-feedback-correct" : "quiz-feedback-incorrect");
      wrapper.id = feedbackId;

      var icon = document.createElement("span");
      icon.className = "quiz-feedback-icon";
      icon.setAttribute("aria-hidden", "true");
      icon.textContent = isCorrect ? "\u2713" : "\u2717";

      var textWrap = document.createElement("div");

      var verdict = document.createElement("strong");
      verdict.textContent = isCorrect ? "Correct!" : "Incorrect";

      textWrap.appendChild(verdict);

      if (explanation) {
        var exp = document.createElement("p");
        exp.className = "quiz-feedback-explanation";
        exp.textContent = explanation;
        textWrap.appendChild(exp);
      }

      wrapper.appendChild(icon);
      wrapper.appendChild(textWrap);
      feedbackArea.appendChild(wrapper);
    }

    function handleAnswer(optionIndex) {
      var q = questions[state.currentIndex];
      state.answers[state.currentIndex] = optionIndex;

      if (optionIndex === q.correct) {
        state.score++;
      }

      // Persist after each answer so partial progress survives page reload.
      saveProgress(quizId, state);

      renderQuestion();
      updateProgress();
      feedbackArea.focus();
    }

    function showResults() {
      state.finished = true;
      saveProgress(quizId, state);

      questionArea.innerHTML = "";
      feedbackArea.innerHTML = "";
      nav.innerHTML = "";

      resultsArea.hidden = false;
      resultsArea.innerHTML = "";

      var pct = Math.round((state.score / questions.length) * 100);

      var heading = document.createElement("h3");
      heading.className = "quiz-results-heading";
      heading.textContent = "Quiz Complete!";
      resultsArea.appendChild(heading);

      var scoreLine = document.createElement("p");
      scoreLine.className = "quiz-results-score";
      scoreLine.textContent = "You scored " + state.score + " out of " +
        questions.length + " (" + pct + "%)";
      resultsArea.appendChild(scoreLine);

      // Breakdown list
      var breakdown = document.createElement("ul");
      breakdown.className = "quiz-breakdown";
      breakdown.setAttribute("aria-label", "Question-by-question breakdown");

      questions.forEach(function (q, i) {
        var li = document.createElement("li");
        li.className = "quiz-breakdown-item";

        var icon = document.createElement("span");
        icon.setAttribute("aria-hidden", "true");

        var userAns = state.answers[i];
        var wasCorrect = userAns === q.correct;

        icon.textContent = wasCorrect ? "\u2713" : "\u2717";
        icon.className = wasCorrect ? "quiz-breakdown-correct" : "quiz-breakdown-incorrect";

        var label = document.createElement("span");
        label.textContent = "Q" + (i + 1) + ": " + q.question;

        li.appendChild(icon);
        li.appendChild(label);
        breakdown.appendChild(li);
      });
      resultsArea.appendChild(breakdown);

      // Retake button
      var retakeBtn = document.createElement("button");
      retakeBtn.type = "button";
      retakeBtn.className = "quiz-btn quiz-btn-retake";
      retakeBtn.textContent = "Retake Quiz";
      retakeBtn.setAttribute("aria-label", "Retake this quiz from the beginning");
      retakeBtn.addEventListener("click", function () {
        clearProgress(quizId);
        state.currentIndex = 0;
        state.answers = [];
        state.score = 0;
        state.finished = false;
        resultsArea.hidden = true;
        nav.innerHTML = "";

        // Rebuild navigation buttons.
        nav.appendChild(prevBtn);
        nav.appendChild(nextBtn);
        updateProgress();
        renderQuestion();
      });
      resultsArea.appendChild(retakeBtn);
    }

    // ── Navigation handlers ──

    prevBtn.addEventListener("click", function () {
      if (state.currentIndex > 0) {
        state.currentIndex--;
        renderQuestion();
        updateProgress();
      }
    });

    nextBtn.addEventListener("click", function () {
      if (state.currentIndex < questions.length - 1) {
        state.currentIndex++;
        renderQuestion();
        updateProgress();
      } else if (state.answers[state.currentIndex] !== null) {
        showResults();
      }
    });

    // ── Initial render ──

    updateProgress();

    if (state.finished) {
      showResults();
    } else {
      renderQuestion();
    }
  }

  // ── Initialization ─────────────────────────────────────────────────────────

  function init() {
    var containers = document.querySelectorAll(".quiz");

    containers.forEach(function (container) {
      var raw = container.getAttribute("data-questions");
      if (!raw) {
        container.innerHTML = "";
        var err = document.createElement("div");
        err.setAttribute("role", "alert");
        err.textContent = "Quiz error: missing data-questions attribute.";
        container.appendChild(err);
        return;
      }

      var questions;
      try {
        questions = JSON.parse(raw);
      } catch (e) {
        container.innerHTML = "";
        var err = document.createElement("div");
        err.setAttribute("role", "alert");
        err.textContent = "Quiz error: invalid JSON in data-questions.";
        container.appendChild(err);
        return;
      }

      if (!Array.isArray(questions) || questions.length === 0) {
        container.innerHTML = "";
        var err = document.createElement("div");
        err.setAttribute("role", "alert");
        err.textContent = "Quiz error: data-questions must be a non-empty array.";
        container.appendChild(err);
        return;
      }

      // Validate structure of each question.
      for (var i = 0; i < questions.length; i++) {
        var q = questions[i];
        if (!q.question || !Array.isArray(q.options) || q.options.length < 2 ||
            typeof q.correct !== "number" || q.correct < 0 || q.correct >= q.options.length) {
          container.innerHTML = "";
          var err = document.createElement("div");
          err.setAttribute("role", "alert");
          err.textContent = "Quiz error: question " + (i + 1) + " has invalid structure.";
          container.appendChild(err);
          return;
        }
      }

      buildQuiz(container, questions);
    });
  }

  // MkDocs Material uses instant navigation; re-init on page load.
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  // Support MkDocs Material's instant loading (document$ observable).
  if (typeof document$ !== "undefined" && typeof document$.subscribe === "function") {
    document$.subscribe(init);
  }
})();
