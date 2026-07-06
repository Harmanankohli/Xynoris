(function () {
  "use strict";

  // Material for MkDocs renders mermaid diagrams into a CLOSED shadow root
  // on a div.mermaid host, so the SVG is unreachable via querySelector or
  // el.shadowRoot. Wrap attachShadow before Material's async render runs to
  // keep a reference to each mermaid host's shadow root.
  var mermaidShadowRoots = typeof WeakMap !== "undefined" ? new WeakMap() : null;

  // CSS injected into every mermaid shadow root.
  // – svg/background: tracks --md-default-bg-color which cascades from the
  //   document into closed shadow roots and adapts live on theme toggle.
  // – :host-context dark-mode rules: diagram style-directives (e.g.
  //   "style Convex fill:#e8f5e9") write hardcoded light fills as inline
  //   style attributes that CSS variables cannot override. fill-opacity:.15
  //   makes those fills nearly transparent so the dark background shows
  //   through while the strokes still provide colour identity.
  // NOTE: this CSS is only safe inside a shadow root. Never insert it as a
  // <style> in a regular DOM context — svg{background:...!important} would
  // apply to every SVG on the page (icons, logos, etc.) and cause distortion.
  var SHADOW_THEME_CSS =
    "svg{background:var(--md-default-bg-color)!important}" +
    ".background,svg>rect:first-child{fill:var(--md-default-bg-color)!important}" +
    ":host-context([data-md-color-scheme=slate]) .cluster rect[style]," +
    ":host-context([data-md-color-scheme=slate]) .node rect[style]," +
    ":host-context([data-md-color-scheme=slate]) .node circle[style]," +
    ":host-context([data-md-color-scheme=slate]) .node polygon[style]," +
    ":host-context([data-md-color-scheme=slate]) .node ellipse[style]," +
    ":host-context([data-md-color-scheme=slate]) .node path[style]" +
    "{fill-opacity:.15!important}";

  if (mermaidShadowRoots && Element.prototype.attachShadow) {
    var nativeAttachShadow = Element.prototype.attachShadow;
    Element.prototype.attachShadow = function (init) {
      var shadow = nativeAttachShadow.call(this, init);
      if (this.classList && this.classList.contains("mermaid")) {
        mermaidShadowRoots.set(this, shadow);
        // MutationObserver fires as a microtask after s.innerHTML = svg is set,
        // so our <style> appends after the content (not overwritten by innerHTML)
        var mo = new MutationObserver(function () {
          mo.disconnect();
          var style = document.createElement("style");
          style.textContent = SHADOW_THEME_CSS;
          shadow.appendChild(style);
        });
        mo.observe(shadow, { childList: true });
      }
      return shadow;
    };
  }

  function getDiagramSvg(el) {
    var svg = el.querySelector("svg");
    if (svg) return svg;
    if (el.shadowRoot) {
      svg = el.shadowRoot.querySelector("svg");
      if (svg) return svg;
    }
    if (mermaidShadowRoots) {
      var shadow = mermaidShadowRoots.get(el);
      if (shadow) return shadow.querySelector("svg");
    }
    return null;
  }

  var overlay = null;
  var currentScale = 1;
  var minScale = 0.5;
  var maxScale = 5;
  var translateX = 0;
  var translateY = 0;
  var isDragging = false;
  var dragStartX = 0;
  var dragStartY = 0;
  var startTranslateX = 0;
  var startTranslateY = 0;

  function createOverlay() {
    if (overlay) return overlay;

    overlay = document.createElement("div");
    overlay.className = "diagram-zoom-overlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-label", "Diagram zoom view");

    var toolbar = document.createElement("div");
    toolbar.className = "diagram-zoom-toolbar";

    var zoomInBtn = document.createElement("button");
    zoomInBtn.type = "button";
    zoomInBtn.className = "diagram-zoom-btn";
    zoomInBtn.textContent = "+";
    zoomInBtn.setAttribute("aria-label", "Zoom in");
    zoomInBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      setScale(currentScale * 1.3);
    });

    var zoomOutBtn = document.createElement("button");
    zoomOutBtn.type = "button";
    zoomOutBtn.className = "diagram-zoom-btn";
    zoomOutBtn.textContent = "−";
    zoomOutBtn.setAttribute("aria-label", "Zoom out");
    zoomOutBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      setScale(currentScale / 1.3);
    });

    var resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "diagram-zoom-btn";
    resetBtn.textContent = "Reset";
    resetBtn.setAttribute("aria-label", "Reset zoom");
    resetBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      currentScale = 1;
      translateX = 0;
      translateY = 0;
      applyTransform();
    });

    var closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "diagram-zoom-btn diagram-zoom-close";
    closeBtn.textContent = "✕";
    closeBtn.setAttribute("aria-label", "Close zoom view");
    closeBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      closeOverlay();
    });

    toolbar.appendChild(zoomInBtn);
    toolbar.appendChild(zoomOutBtn);
    toolbar.appendChild(resetBtn);
    toolbar.appendChild(closeBtn);

    var container = document.createElement("div");
    container.className = "diagram-zoom-container";

    overlay.appendChild(toolbar);
    overlay.appendChild(container);

    overlay.addEventListener("click", function (e) {
      if (e.target === overlay) closeOverlay();
    });

    overlay.addEventListener("wheel", function (e) {
      e.preventDefault();
      var delta = e.deltaY > 0 ? 0.9 : 1.1;
      setScale(currentScale * delta);
    }, { passive: false });

    container.addEventListener("mousedown", function (e) {
      isDragging = true;
      dragStartX = e.clientX;
      dragStartY = e.clientY;
      startTranslateX = translateX;
      startTranslateY = translateY;
      container.style.cursor = "grabbing";
      e.preventDefault();
    });

    document.addEventListener("mousemove", function (e) {
      if (!isDragging) return;
      translateX = startTranslateX + (e.clientX - dragStartX);
      translateY = startTranslateY + (e.clientY - dragStartY);
      applyTransform();
    });

    document.addEventListener("mouseup", function () {
      if (!isDragging) return;
      isDragging = false;
      if (overlay) {
        var c = overlay.querySelector(".diagram-zoom-container");
        if (c) c.style.cursor = "grab";
      }
    });

    document.body.appendChild(overlay);
    return overlay;
  }

  function applyTransform() {
    if (!overlay) return;
    var container = overlay.querySelector(".diagram-zoom-container");
    var svg = container ? container.querySelector("svg") : null;
    if (svg) {
      svg.style.transform = "translate(" + translateX + "px, " + translateY + "px) scale(" + currentScale + ")";
    }
  }

  function setScale(newScale) {
    currentScale = Math.max(minScale, Math.min(maxScale, newScale));
    applyTransform();
  }

  function openOverlay(svgElement) {
    var ov = createOverlay();
    var container = ov.querySelector(".diagram-zoom-container");
    container.innerHTML = "";

    var clone = svgElement.cloneNode(true);
    clone.removeAttribute("style");
    clone.removeAttribute("width");
    clone.removeAttribute("height");
    clone.style.maxWidth = "90vw";
    clone.style.maxHeight = "80vh";
    clone.style.width = "auto";
    clone.style.height = "auto";
    clone.style.transformOrigin = "center center";
    clone.style.cursor = "grab";

    // Match the overlay SVG background to the active color scheme. The
    // clone's internal <style> uses --md-mermaid-* CSS variables, which in
    // dark mode resolve to light text/strokes — those need a dark background
    // to stay visible (a fixed white background makes them invisible).
    // var(--md-default-bg-color) resolves in the light DOM the same way it
    // does inside the shadow root, so the clone always matches the theme.
    clone.style.background = "var(--md-default-bg-color)";
    clone.style.borderRadius = "8px";
    var bgRect = clone.querySelector(".background");
    if (bgRect) {
      bgRect.style.setProperty("fill", "var(--md-default-bg-color)", "important");
    }

    // The shadow root's :host-context(...) fill-opacity rules don't apply to
    // the clone (it lives in the light DOM), so re-apply them inline: diagram
    // style-directives write hardcoded light fills that would clash with the
    // dark background.
    if (document.body.getAttribute("data-md-color-scheme") === "slate") {
      var styledShapes = clone.querySelectorAll(
        ".cluster rect[style], .node rect[style], .node circle[style]," +
        ".node polygon[style], .node ellipse[style], .node path[style]"
      );
      styledShapes.forEach(function (shape) {
        shape.style.setProperty("fill-opacity", ".15", "important");
      });
    }

    container.appendChild(clone);

    currentScale = 1;
    translateX = 0;
    translateY = 0;

    ov.classList.add("active");
    document.body.style.overflow = "hidden";
  }

  function closeOverlay() {
    if (overlay) {
      overlay.classList.remove("active");
      document.body.style.overflow = "";
    }
  }

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && overlay && overlay.classList.contains("active")) {
      closeOverlay();
    }
  });

  function attachZoom(el) {
    if (el.getAttribute("data-zoom-ready")) return;
    var svg = getDiagramSvg(el);
    if (!svg) return;
    el.setAttribute("data-zoom-ready", "true");
    el.style.cursor = "zoom-in";
    el.setAttribute("title", "Click to zoom diagram");
    el.addEventListener("click", function (e) {
      var s = getDiagramSvg(el);
      if (!s) return;
      e.preventDefault();
      e.stopPropagation();
      openOverlay(s);
    });
  }

  function scanAndAttach() {
    var diagrams = document.querySelectorAll("pre.mermaid, .mermaid");
    diagrams.forEach(function (el) {
      if (getDiagramSvg(el)) {
        attachZoom(el);
      }
    });
  }

  function observeMermaid() {
    scanAndAttach();

    var observer = new MutationObserver(function (mutations) {
      var dominated = false;
      for (var i = 0; i < mutations.length; i++) {
        for (var j = 0; j < mutations[i].addedNodes.length; j++) {
          var node = mutations[i].addedNodes[j];
          if (node.nodeType === 1 && (
            node.tagName.toUpperCase() === "SVG" ||
            (node.classList && node.classList.contains("mermaid")) ||
            (node.querySelector && node.querySelector("svg, .mermaid"))
          )) {
            dominated = true;
            break;
          }
        }
        if (dominated) break;
      }
      if (dominated) {
        scanAndAttach();
      }
    });

    var content = document.querySelector(".md-content") || document.body;
    observer.observe(content, { childList: true, subtree: true });

    return observer;
  }

  var currentObserver = null;

  function init() {
    if (currentObserver) {
      currentObserver.disconnect();
    }
    currentObserver = observeMermaid();
    setTimeout(scanAndAttach, 500);
    setTimeout(scanAndAttach, 2000);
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
