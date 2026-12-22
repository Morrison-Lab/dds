-- PDF only. LaTeX cannot nest callout boxes, so Quarto prints a callout inside
-- another one as a quote headed by its type name: an exercise in a `.grad-only`
-- callout got a stray "Exr" above it, and its solution a second "Solution"
-- (dds#130). A theorem-type or solution environment prints its own numbered
-- heading, so inside a callout this drops the inner box and keeps the
-- environment. Other nested callouts stay, since their title is the only thing
-- that says what they are.
-- Must run after the callouty-theorem and custom-callout filters, which make
-- both the inner and the outer boxes.

local environments = { Theorem = true, Proof = true }

-- Inside a callout's content, a custom node is still its serialized Div:
-- one child Div per slot, holding that slot's blocks.
local function is_custom(block, types)
  return block ~= nil and block.t == "Div"
    and types[block.attributes["__quarto_custom_type"]] == true
end

local function unbox(div)
  if not is_custom(div, { Callout = true }) then
    return nil
  end
  for _, slot in ipairs(div.content) do
    if #slot.content == 1 and is_custom(slot.content[1], environments) then
      return slot.content
    end
  end
end

return {
  {
    Callout = function(outer)
      outer.content = pandoc.Blocks(outer.content):walk({ Div = unbox })
      return outer
    end
  }
}
