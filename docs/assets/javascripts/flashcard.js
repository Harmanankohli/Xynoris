(function () {
  "use strict";

  var STORAGE_PREFIX = "flashcard_progress_";

  function getDeckId(el) {
    return el.getAttribute("data-deck-id") || "default";
  }

  function loadProgress(deckId) {
    try {
      var raw = localStorage.getItem(STORAGE_PREFIX + deckId);
      return raw ? JSON.parse(raw) : {};
    } catch (e) {
      return {};
    }
  }

  function saveProgress(deckId, data) {
    try {
      localStorage.setItem(STORAGE_PREFIX + deckId, JSON.stringify(data));
    } catch (e) {}
  }

  function shuffle(arr) {
    for (var i = arr.length - 1; i > 0; i--) {
      var j = Math.floor(Math.random() * (i + 1));
      var tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  function buildDeck(container) {
    var cards;
    try {
      cards = JSON.parse(container.getAttribute("data-cards"));
    } catch (e) {
      container.textContent = "Error: invalid flashcard data.";
      return;
    }
    if (!Array.isArray(cards) || cards.length === 0) {
      container.textContent = "No flashcards found.";
      return;
    }

    var deckId = getDeckId(container);
    var progress = loadProgress(deckId);
    var order = cards.map(function (_, i) { return i; });
    var pos = 0;
    var flipped = false;

    // --- Build DOM ---
    container.innerHTML = "";
    container.classList.add("flashcard-deck");
    container.setAttribute("role", "region");
    container.setAttribute("aria-label", "Flashcard");

    // Controls row
    var controls = document.createElement("div");
    controls.className = "flashcard-controls";

    var counter = document.createElement("span");
    counter.className = "flashcard-counter";

    var btnShuffle = document.createElement("button");
    btnShuffle.className = "flashcard-btn";
    btnShuffle.textContent = "Shuffle";
    btnShuffle.setAttribute("aria-label", "Shuffle deck");

    var btnReset = document.createElement("button");
    btnReset.className = "flashcard-btn";
    btnReset.textContent = "Reset progress";
    btnReset.setAttribute("aria-label", "Reset all progress");

    controls.appendChild(counter);
    controls.appendChild(btnShuffle);
    controls.appendChild(btnReset);

    // Card scene
    var scene = document.createElement("div");
    scene.className = "flashcard-scene";
    scene.setAttribute("aria-live", "polite");

    var card = document.createElement("div");
    card.className = "flashcard-card";
    card.setAttribute("role", "button");
    card.setAttribute("tabindex", "0");
    card.setAttribute("aria-label", "Show Answer");
    card.setAttribute("aria-pressed", "false");

    var front = document.createElement("div");
    front.className = "flashcard-face flashcard-face--front";
    var frontLabel = document.createElement("span");
    frontLabel.className = "flashcard-face-label";
    frontLabel.textContent = "Question";
    var frontText = document.createElement("div");
    front.appendChild(frontLabel);
    front.appendChild(frontText);

    var back = document.createElement("div");
    back.className = "flashcard-face flashcard-face--back";
    var backLabel = document.createElement("span");
    backLabel.className = "flashcard-face-label";
    backLabel.textContent = "Answer";
    var backText = document.createElement("div");
    back.appendChild(backLabel);
    back.appendChild(backText);

    card.appendChild(front);
    card.appendChild(back);
    scene.appendChild(card);

    // Actions
    var actions = document.createElement("div");
    actions.className = "flashcard-actions";

    var btnKnow = document.createElement("button");
    btnKnow.className = "flashcard-action flashcard-action--know";
    btnKnow.textContent = "Know it";
    btnKnow.disabled = true;

    var btnReview = document.createElement("button");
    btnReview.className = "flashcard-action flashcard-action--review";
    btnReview.textContent = "Review again";
    btnReview.disabled = true;

    actions.appendChild(btnKnow);
    actions.appendChild(btnReview);

    // Progress bar
    var progWrap = document.createElement("div");
    progWrap.className = "flashcard-progress";
    var progBar = document.createElement("div");
    progBar.className = "flashcard-progress-bar";
    progWrap.appendChild(progBar);

    // Complete message
    var complete = document.createElement("div");
    complete.className = "flashcard-complete";
    complete.style.display = "none";
    complete.innerHTML =
      '<h3>Deck complete!</h3>' +
      '<p class="flashcard-complete-stats"></p>' +
      '<button class="flashcard-btn flashcard-btn--restart">Restart</button>';

    container.appendChild(controls);
    container.appendChild(scene);
    container.appendChild(actions);
    container.appendChild(progWrap);
    container.appendChild(complete);

    // --- Helpers ---
    function cardKey(idx) {
      return deckId + "_" + idx;
    }

    function knownCount() {
      var n = 0;
      for (var k in progress) {
        if (progress[k] === "known") n++;
      }
      return n;
    }

    function updateUI() {
      if (pos >= order.length) {
        scene.style.display = "none";
        actions.style.display = "none";
        progWrap.style.display = "none";
        complete.style.display = "";
        var stats = complete.querySelector(".flashcard-complete-stats");
        stats.textContent =
          knownCount() + " of " + cards.length + " marked as known.";
        counter.textContent = "Complete";
        return;
      }

      scene.style.display = "";
      actions.style.display = "";
      progWrap.style.display = "";
      complete.style.display = "none";

      var idx = order[pos];
      frontText.textContent = cards[idx].front;
      backText.textContent = cards[idx].back;
      counter.textContent = "Card " + (pos + 1) + " / " + order.length;

      // Reset flip
      flipped = false;
      card.classList.remove("is-flipped");
      btnKnow.disabled = true;
      btnReview.disabled = true;
      card.setAttribute("aria-pressed", "false");
      card.setAttribute("aria-label", "Show Answer");
      front.setAttribute("aria-hidden", "false");
      back.setAttribute("aria-hidden", "true");

      progBar.style.width = (knownCount() / cards.length * 100) + "%";
    }

    function flipCard() {
      if (pos >= order.length) return;
      flipped = !flipped;
      card.classList.toggle("is-flipped", flipped);
      if (flipped) {
        btnKnow.disabled = false;
        btnReview.disabled = false;
      }
      card.setAttribute("aria-pressed", flipped ? "true" : "false");
      card.setAttribute("aria-label", flipped ? "Hide Answer" : "Show Answer");
      front.setAttribute("aria-hidden", flipped ? "true" : "false");
      back.setAttribute("aria-hidden", flipped ? "false" : "true");
    }

    function advance(status) {
      if (pos >= order.length) return;
      var idx = order[pos];
      progress[cardKey(idx)] = status;
      saveProgress(deckId, progress);
      pos++;
      updateUI();
    }

    // --- Event wiring ---
    card.addEventListener("click", flipCard);
    card.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        flipCard();
      }
    });

    btnKnow.addEventListener("click", function () {
      advance("known");
    });

    btnReview.addEventListener("click", function () {
      advance("review");
    });

    btnShuffle.addEventListener("click", function () {
      shuffle(order);
      pos = 0;
      flipped = false;
      updateUI();
    });

    btnReset.addEventListener("click", function () {
      progress = {};
      saveProgress(deckId, progress);
      pos = 0;
      updateUI();
    });

    complete
      .querySelector(".flashcard-btn--restart")
      .addEventListener("click", function () {
        shuffle(order);
        pos = 0;
        updateUI();
      });

    // Prioritise review cards: put cards marked for review first
    order.sort(function (a, b) {
      var pa = progress[cardKey(a)] || "";
      var pb = progress[cardKey(b)] || "";
      if (pa === "review" && pb !== "review") return -1;
      if (pb === "review" && pa !== "review") return 1;
      return 0;
    });

    // Skip already-known cards initially
    while (pos < order.length && progress[cardKey(order[pos])] === "known") {
      pos++;
    }

    updateUI();
  }

  // --- Init all decks on page ---
  function init() {
    var decks = document.querySelectorAll(".flashcard-deck");
    for (var i = 0; i < decks.length; i++) {
      buildDeck(decks[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
