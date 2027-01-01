// Adds a panel under the page title that folds or opens every callout of one kind
// (definitions, examples, proofs, solutions, ...). Loaded by fold-controls.lua.
//
// The browser remembers each choice, so it holds on the site's other pages too.
// A link to a block inside a folded callout opens that callout.
(function () {
  "use strict";

  var STORE = "callouty-folds";
  var COLLAPSE = ":scope > .callout-collapse";
  // Quarto gives a theorem-type or proof-type div a class for its environment, and
  // a plain theorem or proof only the general one, so the general two come last.
  var KINDS = [
    ["definition", "Definitions"], ["lemma", "Lemmas"], ["corollary", "Corollaries"],
    ["proposition", "Propositions"], ["conjecture", "Conjectures"], ["algorithm", "Algorithms"],
    ["example", "Examples"], ["exercise", "Exercises"], ["solution", "Solutions"],
    ["remark", "Remarks"], ["theorem", "Theorems"], ["proof", "Proofs"]
  ];

  // Storage can be blocked, or hold something another script wrote.
  function savedChoices() {
    try {
      var saved = JSON.parse(localStorage.getItem(STORE));
      return saved && typeof saved === "object" ? saved : {};
    } catch (e) {
      return {};
    }
  }

  function saveChoice(kind, open) {
    var saved = savedChoices();
    saved[kind] = open;
    try {
      localStorage.setItem(STORE, JSON.stringify(saved));
    } catch (e) { /* the choice then lasts for this page only */ }
  }

  function isOpen(callout) {
    return callout.querySelector(COLLAPSE).classList.contains("show");
  }

  // The classes and the attribute that Bootstrap's own fold sets, without its
  // animation, which would run on dozens of callouts at once. They go on the element
  // that toggles the fold: the title bar, or the chevron in it once a script such as
  // qwx's a11y.js has made that the button.
  function setOpen(callout, open) {
    callout.querySelector(COLLAPSE).classList.toggle("show", open);
    var toggle = callout.querySelector(":scope > .callout-header[data-bs-toggle], :scope > .callout-header [data-bs-toggle]");
    toggle.classList.toggle("collapsed", !open);
    toggle.setAttribute("aria-expanded", String(open));
  }

  // The page's foldable callouts, by kind, in the order of KINDS.
  function calloutsByKind() {
    var found = new Map(KINDS.map(function (kind) { return [kind[0], []]; }));
    document.querySelectorAll(".callout > .callout-collapse").forEach(function (fold) {
      var block = fold.querySelector(":scope > .callout-body > :is(.theorem, .proof)");
      if (!block) { return; }
      var kind = KINDS.find(function (k) { return block.classList.contains(k[0]); });
      found.get(kind[0]).push(fold.parentElement);
    });
    return found;
  }

  function checkbox(kind, label, callouts) {
    var input = document.createElement("input");
    input.type = "checkbox";
    input.checked = callouts.some(isOpen);
    input.addEventListener("change", function () {
      callouts.forEach(function (callout) { setOpen(callout, input.checked); });
      saveChoice(kind, input.checked);
    });
    var row = document.createElement("label");
    row.append(input, label + " (" + callouts.length + ")");
    return row;
  }

  function buildPanel(found) {
    var panel = document.createElement("details");
    panel.className = "callouty-folds";
    var summary = document.createElement("summary");
    summary.textContent = "Choose which blocks are open";
    var boxes = document.createElement("fieldset");
    boxes.setAttribute("aria-label", "Kinds of block that are open");
    KINDS.forEach(function (kind) {
      var callouts = found.get(kind[0]);
      if (callouts.length) { boxes.append(checkbox(kind[0], kind[1], callouts)); }
    });
    panel.append(summary, boxes);
    return panel;
  }

  // Opens every folded callout around the element the address bar names, and
  // scrolls to it, since a browser cannot scroll to a hidden element.
  function revealTarget() {
    var target = null;
    try {
      target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    } catch (e) { /* a malformed escape names no element */ }
    if (!target) { return; }
    var opened = false;
    for (var at = target.closest(".callout"); at; at = at.parentElement.closest(".callout")) {
      if (at.querySelector(COLLAPSE) && !isOpen(at)) {
        setOpen(at, true);
        opened = true;
      }
    }
    if (opened) { target.scrollIntoView(); }
  }

  document.addEventListener("DOMContentLoaded", function () {
    var found = calloutsByKind();
    if (!Array.from(found.values()).some(function (callouts) { return callouts.length; })) { return; }
    var saved = savedChoices();
    found.forEach(function (callouts, kind) {
      if (typeof saved[kind] !== "boolean") { return; }
      callouts.forEach(function (callout) { setOpen(callout, saved[kind]); });
    });
    var panel = buildPanel(found);
    var main = document.querySelector("main") || document.body;
    var title = main.querySelector(":scope > #title-block-header");
    if (title) { title.after(panel); } else { main.prepend(panel); }

    revealTarget();
    window.addEventListener("hashchange", revealTarget);
    // A second click on a link to the current #id does not change the hash.
    document.addEventListener("click", function (event) {
      var link = event.target.closest && event.target.closest("a[href*='#']");
      if (link && link.hash === location.hash) { setTimeout(revealTarget); }
    });
  });
})();
