-- pdf-figure-alt.lua: keep a figure's alt text in the PDF handouts.
--
-- A chunk's `fig-alt` reaches Pandoc as an attribute of the image, `fig-alt`.
-- Quarto turns it into the `alt` that LaTeX writes into the tagged PDF only when
-- the chunk's own label starts with `fig-`. Most figures here sit in a
-- `::: {#fig-...}` div instead, so their alt text was dropped, and the PDF gave
-- a screen reader the image's file name.
-- An image that already has an `alt` keeps it.
-- Pandoc writes a straight apostrophe as a LaTeX command that ends up in the
-- alt text as code, so it becomes a curly one, which Pandoc writes as `'`.

if not quarto.doc.is_format("pdf") then
  return {}
end

return {
  {
    Image = function(img)
      local text = img.attributes["alt"] or img.attributes["fig-alt"]
      if text and text ~= "" then
        img.attributes["alt"] = text:gsub("'", "\u{2019}")
        return img
      end
    end,
  },
}
