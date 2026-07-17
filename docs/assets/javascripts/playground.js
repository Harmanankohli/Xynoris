(function () {
  "use strict";

  var pyodideLoaded = false;
  var pyodideReady = false;

  function loadPyodide(callback) {
    if (pyodideLoaded) {
      callback();
      return;
    }

    var script = document.createElement("script");
    script.src = "https://cdn.jsdelivr.net/pyodide/v0.24.1/full/pyodide.js";
    script.onload = function () {
      pyodideLoaded = true;
      callback();
    };
    document.head.appendChild(script);
  }

  function initPlayground(container) {
    var code = container.getAttribute("data-code") || "# Write your code here\nprint('Hello, World!')";
    var outputId = "playground-output-" + Math.random().toString(36).substr(2, 9);

    container.innerHTML = "";
    container.classList.add("playground-container");

    var toolbar = document.createElement("div");
    toolbar.className = "playground-toolbar";

    var runBtn = document.createElement("button");
    runBtn.className = "playground-run-btn";
    runBtn.textContent = "Run";
    runBtn.onclick = function () {
      runCode(container, codeEditor.value, outputEl);
    };

    var resetBtn = document.createElement("button");
    resetBtn.className = "playground-reset-btn";
    resetBtn.textContent = "Reset";
    resetBtn.onclick = function () {
      outputEl.textContent = "";
      outputEl.className = "playground-output";
    };

    toolbar.appendChild(runBtn);
    toolbar.appendChild(resetBtn);

    var codeEditor = document.createElement("textarea");
    codeEditor.className = "playground-editor";
    codeEditor.value = code;
    codeEditor.spellcheck = false;

    var outputEl = document.createElement("pre");
    outputEl.className = "playground-output";
    outputEl.id = outputId;

    container.appendChild(toolbar);
    container.appendChild(codeEditor);
    container.appendChild(outputEl);
  }

  function runCode(container, code, outputEl) {
    outputEl.textContent = "Loading Python runtime...";
    outputEl.className = "playground-output loading";

    loadPyodide(function () {
      if (!pyodideReady) {
        outputEl.textContent = "Initializing Python environment...";
        window.loadPyodide().then(function (pyodide) {
          window.pyodideInstance = pyodide;
          pyodideReady = true;
          executeCode(code, outputEl);
        });
      } else {
        executeCode(code, outputEl);
      }
    });
  }

  function executeCode(code, outputEl) {
    outputEl.className = "playground-output running";

    try {
      window.pyodideInstance.runPython(`
import sys
from io import StringIO
sys.stdout = StringIO()
sys.stderr = StringIO()
`);
      window.pyodideInstance.runPython(code);

      var stdout = window.pyodideInstance.runPython("sys.stdout.getvalue()");
      var stderr = window.pyodideInstance.runPython("sys.stderr.getvalue()");

      window.pyodideInstance.runPython("sys.stdout = sys.__stdout__\nsys.stderr = sys.__stderr__");

      var output = stdout;
      if (stderr) {
        output += "\n" + stderr;
      }

      outputEl.textContent = output || "(no output)";
      outputEl.className = "playground-output success";
    } catch (err) {
      outputEl.textContent = "Error: " + err.message;
      outputEl.className = "playground-output error";
    }
  }

  function init() {
    var containers = document.querySelectorAll(".playground");
    containers.forEach(initPlayground);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
