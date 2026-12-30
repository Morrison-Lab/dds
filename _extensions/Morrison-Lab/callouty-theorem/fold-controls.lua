-- Opt-in companion of callouty-theorem: a panel under the page title with one
-- checkbox for each kind of block on the page (definitions, proofs, solutions, ...).
-- Clearing a box folds every block of that kind, and ticking it opens them again.
--
-- This filter only loads fold-controls.js, which builds the panel in the browser
-- from the foldable callouts it finds there.
--
-- Opt in with `fold-controls: true` in the project or page metadata.
-- HTML only: reveal.js decks, PDF and Word are unchanged.

function Meta(meta)
  if not quarto.doc.is_format("html") or quarto.doc.is_format("revealjs") then
    return nil
  end
  local option = meta["fold-controls"]
  if option == nil or pandoc.utils.stringify(option) ~= "true" then return nil end
  quarto.doc.add_html_dependency({
    name = "fold-controls",
    version = "1.0.1",
    stylesheets = { "fold-controls.css" },
    scripts = { "fold-controls.js" },
  })
  return nil
end
