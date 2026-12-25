-- table-header-links.lua: PDF only. A link in a table's header stays clickable
-- but gets no footnote.
--
-- `links-as-notes` prints each link's address as a footnote. Pandoc sets a
-- header cell in its own minipage, and in a tagged PDF LaTeX prints a
-- minipage's footnotes inside it, on top of the header's text.
-- `\ddsHref`, set in _quarto-website.yml, is a link with no footnote.
-- Must follow unlink-pages.lua, which turns links to other pages into text.

if not quarto.doc.is_format("pdf") then
  return {}
end

local function plain_href(link)
  local url = link.target:gsub("([#%%])", "\\%1")
  local out = pandoc.Inlines({ pandoc.RawInline("latex", "\\ddsHref{" .. url .. "}{") })
  out:extend(link.content)
  out:insert(pandoc.RawInline("latex", "}"))
  return out
end

return {
  {
    Table = function(tbl)
      -- Each part is written back, since these fields can be copies.
      local head = tbl.head
      head.rows = head.rows:map(function(row)
        row.cells = row.cells:map(function(cell)
          cell.contents = cell.contents:walk({ Link = plain_href })
          return cell
        end)
        return row
      end)
      tbl.head = head
      return tbl
    end,
  },
}
