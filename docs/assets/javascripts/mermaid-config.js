(function () {
  "use strict";

  // Configure mermaid theme to match Material's color scheme.
  // Material for MkDocs 9+ natively supports mermaid theming, but we hook in
  // here to guarantee the correct theme is set before diagrams render.
  function getTheme() {
    return document.body.getAttribute("data-md-color-scheme") === "slate"
      ? "dark"
      : "default";
  }

  function applyTheme() {
    if (typeof mermaid === "undefined") return;
    mermaid.initialize({ startOnLoad: false, theme: getTheme() });
  }

  // Watch for dark/light mode toggle
  var schemeObserver = new MutationObserver(function (mutations) {
    for (var i = 0; i < mutations.length; i++) {
      if (mutations[i].attributeName === "data-md-color-scheme") {
        applyTheme();
        break;
      }
    }
  });

  function init() {
    applyTheme();
    schemeObserver.observe(document.body, { attributes: true });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  if (typeof document$ !== "undefined" && typeof document$.subscribe === "function") {
    document$.subscribe(init);
  }
})();
