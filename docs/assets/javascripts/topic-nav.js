(function () {
  "use strict";

  var STORAGE_PREFIX = "topic_nav_";

  // MkDocs use_directory_urls serves foo.md at foo/, which is one level deeper
  // than the source path. Relative .md links need one extra ../ to compensate.
  function resolveMkDocsUrl(url) {
    if (!url || !url.endsWith(".md")) return url;
    var rest = url;
    var ups = 0;
    while (rest.startsWith("../")) { ups++; rest = rest.slice(3); }
    if (rest.startsWith("./")) rest = rest.slice(2);
    rest = rest.slice(0, -3) + "/";
    var prefix = "";
    for (var i = 0; i < ups + 1; i++) prefix += "../";
    return prefix + rest;
  }

  function getPageKey() {
    return location.pathname.replace(/\/$/, "").split("/").pop() || "home";
  }

  function loadCompleted() {
    try {
      var raw = localStorage.getItem(STORAGE_PREFIX + getPageKey());
      return raw ? JSON.parse(raw) : {};
    } catch (e) {
      return {};
    }
  }

  function saveCompleted(data) {
    try {
      localStorage.setItem(STORAGE_PREFIX + getPageKey(), JSON.stringify(data));
    } catch (e) {}
  }

  function buildNavigator(container) {
    var graph;
    try {
      graph = JSON.parse(container.getAttribute("data-graph"));
    } catch (e) {
      container.textContent = "Error: invalid topic graph data.";
      return;
    }

    if (!graph || !graph.current) {
      container.textContent = "No topic graph data found.";
      return;
    }

    var completed = loadCompleted();
    container.innerHTML = "";
    container.classList.add("topic-nav-wrap");

    var svgNS = "http://www.w3.org/2000/svg";

    // SVG connector
    var svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("class", "topic-nav-svg");
    svg.setAttribute("aria-hidden", "true");

    // Render a section
    function renderSection(title, nodes, cssClass) {
      if (!nodes || nodes.length === 0) return null;

      var section = document.createElement("div");
      section.className = "topic-nav-section " + cssClass;

      var heading = document.createElement("div");
      heading.className = "topic-nav-section-title";
      heading.textContent = title;
      section.appendChild(heading);

      nodes.forEach(function (node) {
        var card = document.createElement("a");
        card.className = "topic-nav-card";
        if (node.id && completed[node.id]) {
          card.classList.add("topic-nav-card--done");
        }
        card.href = resolveMkDocsUrl(node.url);
        card.setAttribute("data-node-id", node.id || "");

        var check = document.createElement("span");
        check.className = "topic-nav-check";
        check.textContent = completed[node.id] ? "\u2713" : "\u25CB";
        check.setAttribute("aria-label", completed[node.id] ? "Completed" : "Not completed");

        var label = document.createElement("span");
        label.className = "topic-nav-label";
        label.textContent = node.label;

        var desc = document.createElement("span");
        desc.className = "topic-nav-desc";
        desc.textContent = node.desc || "";

        var inner = document.createElement("span");
        inner.className = "topic-nav-inner";
        inner.appendChild(label);
        if (node.desc) inner.appendChild(desc);

        card.appendChild(check);
        card.appendChild(inner);

        card.addEventListener("click", function (e) {
          if (e.target === check || check.contains(e.target)) {
            e.preventDefault();
            e.stopPropagation();
            var id = card.getAttribute("data-node-id");
            if (id) {
              completed[id] = !completed[id];
              saveCompleted(completed);
              card.classList.toggle("topic-nav-card--done", completed[id]);
              check.textContent = completed[id] ? "\u2713" : "\u25CB";
            }
          }
        });

        section.appendChild(card);
      });

      return section;
    }

    // Current topic card
    var currentSection = document.createElement("div");
    currentSection.className = "topic-nav-section topic-nav-section--current";

    var currentCard = document.createElement("a");
    currentCard.className = "topic-nav-card topic-nav-card--current";
    currentCard.href = resolveMkDocsUrl(graph.current.url);

    var currentLabel = document.createElement("span");
    currentLabel.className = "topic-nav-label";
    currentLabel.textContent = graph.current.label;

    if (graph.current.id && completed[graph.current.id]) {
      currentCard.classList.add("topic-nav-card--done");
    }

    currentCard.appendChild(currentLabel);
    currentSection.appendChild(currentCard);
    container.appendChild(currentSection);

    // Track sections for connector lines
    var sections = [];
    var prereqs = renderSection("Prerequisites", graph.prereqs, "topic-nav-section--prereqs");
    if (prereqs) {
      sections.push(prereqs);
      container.insertBefore(prereqs, currentSection);
    }

    var next = renderSection("Next Steps", graph.next, "topic-nav-section--next");
    if (next) {
      sections.push(next);
      container.appendChild(next);
    }

    var related = renderSection("Related Topics", graph.related, "topic-nav-section--related");
    if (related) {
      sections.push(related);
      container.appendChild(related);
    }

    // Draw SVG connector lines
    function drawConnectors() {
      requestAnimationFrame(function () {
        var containerRect = container.getBoundingClientRect();
        svg.setAttribute("width", containerRect.width);
        svg.setAttribute("height", containerRect.height);
        svg.style.width = containerRect.width + "px";
        svg.style.height = containerRect.height + "px";

        var cards = container.querySelectorAll(".topic-nav-card");
        var current = container.querySelector(".topic-nav-card--current");
        if (!current) return;

        var cx = current.offsetLeft + current.offsetWidth / 2;
        var cy = current.offsetTop + current.offsetHeight / 2;

        while (svg.firstChild) svg.removeChild(svg.firstChild);

        var cs = getComputedStyle(container);
        var lineColor = cs.getPropertyValue("--md-default-fg-color--lightest").trim() || "#ccc";

        cards.forEach(function (card) {
          if (card === current) return;
          var fromX = card.offsetLeft + card.offsetWidth / 2;
          var fromY = card.offsetTop + card.offsetHeight / 2;
          var midY = (fromY + cy) / 2;

          var path = document.createElementNS(svgNS, "path");
          var d = "M" + fromX + "," + fromY +
                  " C" + fromX + "," + midY +
                  " " + cx + "," + midY +
                  " " + cx + "," + cy;
          path.setAttribute("d", d);
          path.setAttribute("stroke", lineColor);
          path.setAttribute("stroke-width", "1.5");
          path.setAttribute("fill", "none");
          path.setAttribute("stroke-dasharray", "5,3");
          svg.appendChild(path);
        });
      });
    }

    container.insertBefore(svg, container.firstChild);
    drawConnectors();

    var ro = new ResizeObserver(function () {
      drawConnectors();
    });
    ro.observe(container);
  }

  function init() {
    var containers = document.querySelectorAll(".topic-nav");
    for (var i = 0; i < containers.length; i++) {
      buildNavigator(containers[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
