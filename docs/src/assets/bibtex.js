// On the Citing page, each BibTeX block is replaced by a "Copy BibTeX" button: the entry is copied
// to the clipboard without being shown. CITATION.md itself keeps the blocks, so GitHub (and this
// page without JavaScript) still shows them.
(function () {
  "use strict";

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    // Older browsers, or a page not served over https/localhost.
    return new Promise(function (resolve, reject) {
      var t = document.createElement("textarea");
      t.value = text;
      t.setAttribute("readonly", "");
      t.style.position = "fixed";
      t.style.opacity = "0";
      document.body.appendChild(t);
      t.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { /* ignore */ }
      document.body.removeChild(t);
      ok ? resolve() : reject();
    });
  }

  function label(button, icon, text) {
    button.innerHTML = '<span class="icon is-small"><i class="fa-solid ' + icon + '"></i></span><span>' + text + "</span>";
  }

  function replace(code) {
    var pre = code.closest("pre");
    if (!pre || pre.dataset.bibtexButton) return;
    pre.dataset.bibtexButton = "1";
    var text = code.textContent.replace(/\s+$/, "") + "\n";
    var b = document.createElement("button");
    b.type = "button";
    b.className = "button is-small bibtex-copy";
    label(b, "fa-copy", "Copy BibTeX");
    b.addEventListener("click", function () {
      copyText(text).then(function () {
        label(b, "fa-check", "Copied");
      }, function () {
        label(b, "fa-xmark", "Copy failed: select the text below");
        pre.hidden = false;
      }).then(function () {
        setTimeout(function () { label(b, "fa-copy", "Copy BibTeX"); }, 2000);
      });
    });
    // The button goes at the bottom of the entry's citation box (the closest quote above the block,
    // past a poster if there is one); with no box, where the block was.
    var box = pre.previousElementSibling;
    while (box && box.tagName !== "BLOCKQUOTE" && !/^H[1-6]$/.test(box.tagName) && box.tagName !== "PRE") {
      box = box.previousElementSibling;
    }
    if (box && box.tagName === "BLOCKQUOTE") {
      // On the box's last line (the doi or link line), at the right, so it takes no line of its own.
      var last = box.lastElementChild;
      if (last && last.tagName === "P") {
        b.classList.add("bibtex-copy-inline");
        last.insertBefore(b, last.firstChild);
      } else {
        var p = document.createElement("p");
        p.className = "bibtex-copy-row";
        p.appendChild(b);
        box.appendChild(p);
      }
    } else {
      pre.parentNode.insertBefore(b, pre);
    }
    pre.hidden = true;
  }

  function init() {
    document.querySelectorAll("pre code.language-bibtex").forEach(replace);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
