(function () {
  "use strict";

  var container = document.getElementById("tag-cloud");
  if (!container) return;

  var tagParam = new URLSearchParams(window.location.search).get("tag");

  // Compute site root: go up one level from /tags/ page
  var siteRoot = window.location.pathname.replace(/tags\/?$/, '');

  fetch(siteRoot + "tags.json")
    .then(function (res) { return res.json(); })
    .then(function (data) {
      var mappings = data.mappings || [];

      if (tagParam) {
        renderTagPage(mappings, tagParam);
      } else {
        renderTagIndex(mappings);
      }
    })
    .catch(function () {
      container.innerHTML = "<p>Could not load tags.</p>";
    });

  function renderTagIndex(mappings) {
    var tagMap = {};
    mappings.forEach(function (m) {
      (m.tags || []).forEach(function (t) {
        if (!tagMap[t]) tagMap[t] = [];
        tagMap[t].push(m.item);
      });
    });

    var names = Object.keys(tagMap).sort();
    var html = '<div class="tag-grid">';
    names.forEach(function (name) {
      var count = tagMap[name].length;
      var url = window.location.pathname + '?tag=' + encodeURIComponent(name);
      html +=
        '<a href="' + url + '" class="tag-chip">' +
          escapeHtml(name) +
          '<span class="tag-count">' + count + '</span>' +
        '</a>';
    });
    html += '</div>';
    container.innerHTML = html;
  }

  function renderTagPage(mappings, tagName) {
    var pages = [];
    mappings.forEach(function (m) {
      if ((m.tags || []).indexOf(tagName) !== -1) {
        pages.push(m.item);
      }
    });
    pages.sort(function (a, b) { return a.title.localeCompare(b.title); });

    var html =
      '<p><a href="' + window.location.pathname + '" class="back-link">&larr; All tags</a></p>' +
      '<h2>Pages tagged "' + escapeHtml(tagName) + '" <span class="tag-count">(' + pages.length + ')</span></h2>' +
      '<ul class="tag-page-list">';
    pages.forEach(function (p) {
      html += '<li><a href="' + siteRoot + p.url + '">' + escapeHtml(p.title) + '</a></li>';
    });
    html += '</ul>';
    container.innerHTML = html;
  }

  function escapeHtml(str) {
    var div = document.createElement('div');
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
  }
})();
