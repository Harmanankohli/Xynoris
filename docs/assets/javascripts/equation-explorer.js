(function () {
  "use strict";

  function buildExplorer(container) {
    var expr = container.getAttribute("data-fn");
    var label = container.getAttribute("data-label") || "";
    var xMin = parseFloat(container.getAttribute("data-xmin")) || -10;
    var xMax = parseFloat(container.getAttribute("data-xmax")) || 10;
    var yMin = parseFloat(container.getAttribute("data-ymin")) || -10;
    var yMax = parseFloat(container.getAttribute("data-ymax")) || 10;
    var params;
    try {
      params = JSON.parse(container.getAttribute("data-params")) || [];
    } catch (e) {
      params = [];
    }

    if (!expr) {
      container.textContent = "Error: no equation provided.";
      return;
    }

    container.innerHTML = "";
    container.classList.add("equation-explorer-wrap");

    var display = document.createElement("div");
    display.className = "equation-display";
    display.textContent = label || expr;

    var canvasWrap = document.createElement("div");
    canvasWrap.className = "equation-canvas-wrap";

    var canvas = document.createElement("canvas");
    canvas.className = "equation-canvas";
    canvasWrap.appendChild(canvas);

    var controls = document.createElement("div");
    controls.className = "equation-controls";

    var paramValues = {};
    params.forEach(function (p) {
      paramValues[p.name] = p.default != null ? p.default : 0;

      var row = document.createElement("div");
      row.className = "equation-param-row";

      var labelEl = document.createElement("label");
      labelEl.className = "equation-param-label";
      labelEl.textContent = (p.label || p.name) + ": ";

      var valueEl = document.createElement("span");
      valueEl.className = "equation-param-value";
      valueEl.textContent = paramValues[p.name];

      var slider = document.createElement("input");
      slider.type = "range";
      slider.className = "equation-slider";
      slider.min = p.min;
      slider.max = p.max;
      slider.step = p.step || (p.max - p.min > 10 ? 0.1 : 0.01);
      slider.value = paramValues[p.name];
      slider.setAttribute("aria-label", p.label || p.name);

      (function (name, valEl) {
        slider.addEventListener("input", function () {
          paramValues[name] = parseFloat(this.value);
          valEl.textContent = paramValues[name];
          draw();
        });
      })(p.name, valueEl);

      row.appendChild(labelEl);
      row.appendChild(valueEl);
      row.appendChild(slider);
      controls.appendChild(row);
    });

    container.appendChild(display);
    container.appendChild(canvasWrap);
    if (params.length > 0) {
      container.appendChild(controls);
    }

    function sizeCanvas() {
      var rect = canvasWrap.getBoundingClientRect();
      var w = rect.width || 600;
      var h = Math.min(Math.round(w * 0.55), 400);
      var dpr = window.devicePixelRatio || 1;
      canvas.style.width = w + "px";
      canvas.style.height = h + "px";
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }

    function draw() {
      var dpr = window.devicePixelRatio || 1;
      var cssW = parseFloat(canvas.style.width) || 600;
      var cssH = parseFloat(canvas.style.height) || 330;

      var ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      var cs = getComputedStyle(container);
      var gridColor = cs.getPropertyValue("--md-default-fg-color--lightest").trim() || "#e0e0e0";
      var axisColor = cs.getPropertyValue("--md-default-fg-color").trim() || "#333";
      var curveColor = cs.getPropertyValue("--md-accent-fg-color").trim() || "#526cfe";
      var textColor = cs.getPropertyValue("--md-default-fg-color--light").trim() || "#888";

      var ml = 45, mr = 15, mt = 15, mb = 30;
      var pw = cssW - ml - mr;
      var ph = cssH - mt - mb;

      function tx(x) { return ml + ((x - xMin) / (xMax - xMin)) * pw; }
      function ty(y) { return mt + ((yMax - y) / (yMax - yMin)) * ph; }

      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 0.5;
      ctx.font = "10px sans-serif";
      ctx.fillStyle = textColor;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";

      var xStep = niceStep(xMax - xMin);
      for (var x = Math.ceil(xMin / xStep) * xStep; x <= xMax; x += xStep) {
        var cx = tx(x);
        ctx.beginPath();
        ctx.moveTo(cx, mt);
        ctx.lineTo(cx, cssH - mb);
        ctx.stroke();
        ctx.fillText(formatNum(x), cx, cssH - mb + 5);
      }

      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      var yStep = niceStep(yMax - yMin);
      for (var y = Math.ceil(yMin / yStep) * yStep; y <= yMax; y += yStep) {
        var cy = ty(y);
        ctx.beginPath();
        ctx.moveTo(ml, cy);
        ctx.lineTo(cssW - mr, cy);
        ctx.stroke();
        ctx.fillText(formatNum(y), ml - 5, cy);
      }

      ctx.strokeStyle = axisColor;
      ctx.lineWidth = 1.5;
      if (yMin <= 0 && yMax >= 0) {
        var cy0 = ty(0);
        ctx.beginPath();
        ctx.moveTo(ml, cy0);
        ctx.lineTo(cssW - mr, cy0);
        ctx.stroke();
      }
      if (xMin <= 0 && xMax >= 0) {
        var cx0 = tx(0);
        ctx.beginPath();
        ctx.moveTo(cx0, mt);
        ctx.lineTo(cx0, cssH - mb);
        ctx.stroke();
      }

      try {
        var paramNames = params.map(function (p) { return p.name; });
        var paramArgs = paramNames.map(function (n) { return paramValues[n]; });
        var fn = new Function("x", ...paramNames, "return " + expr);

        ctx.strokeStyle = curveColor;
        ctx.lineWidth = 2.5;
        ctx.beginPath();

        var steps = Math.max(pw * 2, 300);
        var started = false;

        for (var i = 0; i <= steps; i++) {
          var xv = xMin + (i / steps) * (xMax - xMin);
          var yv;
          try {
            yv = fn(xv, ...paramArgs);
          } catch (e) {
            started = false;
            continue;
          }
          if (yv == null || !isFinite(yv) || yv < yMin || yv > yMax) {
            started = false;
            continue;
          }
          var cxv = tx(xv);
          var cyv = ty(yv);
          if (started) {
            ctx.lineTo(cxv, cyv);
          } else {
            ctx.moveTo(cxv, cyv);
            started = true;
          }
        }
        ctx.stroke();
      } catch (e) {}
    }

    function formatNum(v) {
      if (Math.abs(v) >= 1000) return v.toFixed(0);
      if (Math.abs(v) >= 1) return v.toFixed(v === Math.round(v) ? 0 : 1);
      return v.toFixed(2);
    }

    function niceStep(range) {
      var rough = range / 6;
      var mag = Math.pow(10, Math.floor(Math.log10(rough)));
      if (rough >= 5 * mag) return 5 * mag;
      if (rough >= 2 * mag) return 2 * mag;
      return mag;
    }

    sizeCanvas();
    draw();

    window.addEventListener("resize", function () {
      sizeCanvas();
      draw();
    });
  }

  var ro = new ResizeObserver(function (entries) {
    entries.forEach(function (entry) {
      var container = entry.target;
      if (container._eqDebounce) clearTimeout(container._eqDebounce);
      container._eqDebounce = setTimeout(function () {
        var canvasWrap = container.querySelector(".equation-canvas-wrap");
        if (canvasWrap) {
          var canvas = canvasWrap.querySelector("canvas");
          if (canvas) {
            var rect = canvasWrap.getBoundingClientRect();
            var w = rect.width || 600;
            var h = Math.min(Math.round(w * 0.55), 400);
            var dpr = window.devicePixelRatio || 1;
            canvas.style.width = w + "px";
            canvas.style.height = h + "px";
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);

            var expWrap = container.querySelector(".equation-explorer-wrap") || container;
            var cs = getComputedStyle(expWrap);
            var ctx = canvas.getContext("2d");
            var dpr2 = window.devicePixelRatio || 1;
            ctx.setTransform(dpr2, 0, 0, dpr2, 0, 0);
            ctx.clearRect(0, 0, w, h);

            var event = new Event("resize");
            window.dispatchEvent(event);
          }
        }
      }, 100);
    });
  });

  function init() {
    var containers = document.querySelectorAll(".equation-explorer");
    for (var i = 0; i < containers.length; i++) {
      buildExplorer(containers[i]);
      ro.observe(containers[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
