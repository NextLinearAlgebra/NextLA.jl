// A button in the top bar that hides and shows the left sidebar on wide screens.
// (On narrow screens Documenter's own menu button already does this.) The choice is
// remembered in this browser.
(function () {
  "use strict";
  var KEY = "nextla-docs-sidebar-collapsed";
  var root = document.documentElement;
  var collapsed = false;
  try { collapsed = localStorage.getItem(KEY) === "1"; } catch (e) { /* ignore */ }
  // Set the class before the page is drawn, so a collapsed sidebar does not flash open.
  root.classList.toggle("docs-sidebar-collapsed", collapsed);

  function update(button) {
    var c = root.classList.contains("docs-sidebar-collapsed");
    button.title = c ? "Show the sidebar" : "Hide the sidebar";
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-expanded", c ? "false" : "true");
  }

  function addButton() {
    var navbar = document.querySelector("#documenter .docs-main header.docs-navbar");
    if (!navbar || document.getElementById("docs-sidebar-collapse")) return;
    var b = document.createElement("a");
    b.id = "docs-sidebar-collapse";
    b.href = "#";
    b.className = "docs-navbar-link fa-solid fa-bars is-hidden-touch";
    update(b);
    b.addEventListener("click", function (e) {
      e.preventDefault();
      var c = !root.classList.contains("docs-sidebar-collapsed");
      root.classList.toggle("docs-sidebar-collapsed", c);
      try { localStorage.setItem(KEY, c ? "1" : "0"); } catch (err) { /* ignore */ }
      update(b);
    });
    navbar.insertBefore(b, navbar.firstChild);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", addButton);
  else addButton();
})();
