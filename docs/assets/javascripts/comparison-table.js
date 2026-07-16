(function () {
  "use strict";

  var STORAGE_PREFIX = "comp_table_";

  function getTableId(el) {
    return el.getAttribute("data-table-id") ||
      location.pathname.replace(/\/$/, "").split("/").pop() || "home";
  }

  function loadState(id) {
    try {
      var raw = localStorage.getItem(STORAGE_PREFIX + id);
      return raw ? JSON.parse(raw) : null;
    } catch (e) {
      return null;
    }
  }

  function saveState(id, state) {
    try {
      localStorage.setItem(STORAGE_PREFIX + id, JSON.stringify(state));
    } catch (e) {}
  }

  function buildTable(container) {
    var rows;
    try {
      rows = JSON.parse(container.getAttribute("data-rows"));
    } catch (e) {
      container.textContent = "Error: invalid comparison table data.";
      return;
    }
    if (!Array.isArray(rows) || rows.length === 0) {
      container.textContent = "No data found.";
      return;
    }

    var tableId = getTableId(container);
    var saved = loadState(tableId);
    var columns = Object.keys(rows[0]);
    var sortCol = (saved && saved.sortCol) ? saved.sortCol : null;
    var sortDir = (saved && saved.sortDir) ? saved.sortDir : "asc";
    var filterText = "";

    container.innerHTML = "";
    container.classList.add("comparison-table-wrap");

    var filterInput = document.createElement("input");
    filterInput.className = "comparison-table-filter";
    filterInput.type = "text";
    filterInput.placeholder = "Filter rows...";
    filterInput.setAttribute("aria-label", "Filter table rows");

    var table = document.createElement("table");

    var thead = document.createElement("thead");
    var headerRow = document.createElement("tr");
    columns.forEach(function (col) {
      var th = document.createElement("th");
      th.setAttribute("scope", "col");
      th.setAttribute("tabindex", "0");
      th.setAttribute("role", "columnheader");
      var ariaSort = "none";
      if (sortCol === col) {
        ariaSort = sortDir === "asc" ? "ascending" : "descending";
      }
      th.setAttribute("aria-sort", ariaSort);

      var label = document.createElement("span");
      label.textContent = col;
      th.appendChild(label);

      var arrow = document.createElement("span");
      arrow.className = "comparison-table-arrow";
      if (sortCol === col) {
        arrow.textContent = sortDir === "asc" ? " \u25B2" : " \u25BC";
      }
      th.appendChild(arrow);

      th.addEventListener("click", function () { sortBy(col); });
      th.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          sortBy(col);
        }
      });

      headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    table.appendChild(thead);

    var tbody = document.createElement("tbody");
    table.appendChild(tbody);

    container.appendChild(filterInput);
    container.appendChild(table);

    function render() {
      var filtered = rows.slice();
      if (filterText) {
        var ft = filterText.toLowerCase();
        filtered = filtered.filter(function (row) {
          return columns.some(function (col) {
            return String(row[col]).toLowerCase().indexOf(ft) !== -1;
          });
        });
      }

      if (sortCol) {
        filtered.sort(function (a, b) {
          var va = a[sortCol];
          var vb = b[sortCol];
          if (va == null) va = "";
          if (vb == null) vb = "";
          if (typeof va === "number" && typeof vb === "number") {
            return sortDir === "asc" ? va - vb : vb - va;
          }
          va = String(va).toLowerCase();
          vb = String(vb).toLowerCase();
          if (va < vb) return sortDir === "asc" ? -1 : 1;
          if (va > vb) return sortDir === "asc" ? 1 : -1;
          return 0;
        });
      }

      tbody.innerHTML = "";
      filtered.forEach(function (row) {
        var tr = document.createElement("tr");
        columns.forEach(function (col) {
          var td = document.createElement("td");
          var val = row[col];
          td.textContent = val != null ? val : "";
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    }

    function sortBy(col) {
      if (sortCol === col) {
        sortDir = sortDir === "asc" ? "desc" : "asc";
      } else {
        sortCol = col;
        sortDir = "asc";
      }
      saveState(tableId, { sortCol: sortCol, sortDir: sortDir });
      updateHeaders();
      render();
    }

    function updateHeaders() {
      var headers = headerRow.querySelectorAll("th");
      headers.forEach(function (th, i) {
        var col = columns[i];
        var arrow = th.querySelector(".comparison-table-arrow");
        if (sortCol === col) {
          th.setAttribute("aria-sort", sortDir === "asc" ? "ascending" : "descending");
          arrow.textContent = sortDir === "asc" ? " \u25B2" : " \u25BC";
        } else {
          th.setAttribute("aria-sort", "none");
          arrow.textContent = "";
        }
      });
    }

    filterInput.addEventListener("input", function () {
      filterText = filterInput.value;
      render();
    });

    if (!sortCol && columns.length > 0) {
      sortCol = columns[0];
      sortDir = "asc";
    }

    render();
  }

  function init() {
    var containers = document.querySelectorAll(".comparison-table");
    for (var i = 0; i < containers.length; i++) {
      buildTable(containers[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
