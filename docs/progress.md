---
title: Progress Dashboard
tags:
  - progress
  - "difficulty: beginner"
hide:
  - navigation
  - toc
last_reviewed: 2026-08
---

# Progress Dashboard

Track completed learning topics across foundations, building, research practice, systems, and interview preparation. A completion mark records coverage; use the mastery gates in your chosen study path to decide whether the skill is durable.

<div class="progress-dashboard" id="progress-dashboard">

  <div class="progress-overall">
    <div class="progress-overall-percent" id="overall-percent">--</div>
    <div class="progress-overall-label">topics completed</div>
    <div class="progress-overall-bar">
      <div class="progress-overall-bar-fill" id="overall-bar" style="width: 0%"></div>
    </div>
  </div>

  <h2 class="progress-section-title">By Category</h2>
  <div class="progress-category-grid" id="category-grid"></div>

  <h2 class="progress-section-title">Recently Completed</h2>
  <div class="progress-recent">
    <ul class="progress-recent-list" id="recent-list"></ul>
    <div class="progress-recent-empty" id="recent-empty" style="display:none">
      No topics completed yet. Start studying and mark topics as you go!
    </div>
  </div>

  <div class="progress-reset">
    <button class="progress-reset-btn" id="reset-btn">Reset All Progress</button>
  </div>

</div>

<script>
document.addEventListener("DOMContentLoaded", function () {
  var PT = window.ProgressTracker;
  if (!PT) return;

  // Overall stats
  var overall = PT.getOverallStats();
  document.getElementById("overall-percent").textContent = overall.percent + "%";
  document.getElementById("overall-percent").textContent =
    overall.completed + " / " + overall.total + "  (" + overall.percent + "%)";
  document.getElementById("overall-bar").style.width = overall.percent + "%";

  // Category cards
  var grid = document.getElementById("category-grid");
  var keys = Object.keys(PT.CATEGORIES);
  for (var i = 0; i < keys.length; i++) {
    var key = keys[i];
    var cat = PT.CATEGORIES[key];
    var stats = PT.getCategoryStats(key);

    var tier = "low";
    if (stats.percent === 100) tier = "done";
    else if (stats.percent >= 50) tier = "high";
    else if (stats.percent > 0) tier = "mid";

    var card = document.createElement("div");
    card.className = "progress-category-card progress-tier-" + tier;
    card.innerHTML =
      '<div class="progress-category-header">' +
        '<span class="progress-category-name">' + cat.label + '</span>' +
        '<span class="progress-category-count">' + stats.completed + ' / ' + stats.total + '</span>' +
      '</div>' +
      '<div class="progress-category-bar">' +
        '<div class="progress-category-bar-fill" style="width:' + stats.percent + '%"></div>' +
      '</div>' +
      '<div class="progress-category-percent">' + stats.percent + '%</div>';
    grid.appendChild(card);
  }

  // Recent completions
  var recent = PT.getRecentCompletions(15);
  var list = document.getElementById("recent-list");
  var empty = document.getElementById("recent-empty");

  if (recent.length === 0) {
    empty.style.display = "block";
  } else {
    for (var j = 0; j < recent.length; j++) {
      var r = recent[j];
      var li = document.createElement("li");
      li.className = "progress-recent-item";

      var date = new Date(r.timestamp);
      var timeStr = date.toLocaleDateString(undefined, {
        month: "short",
        day: "numeric",
      });

      li.innerHTML =
        '<span class="progress-recent-check">&#10003;</span>' +
        '<span class="progress-recent-topic">' + r.topicLabel + '</span>' +
        '<span class="progress-recent-cat">' + r.categoryLabel + '</span>' +
        '<span class="progress-recent-time">' + timeStr + '</span>';
      list.appendChild(li);
    }
  }

  // Reset button
  document.getElementById("reset-btn").addEventListener("click", function () {
    if (PT.resetProgress()) {
      window.location.reload();
    }
  });
});
</script>
