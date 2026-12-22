-- PDF only. LaTeX cannot nest callout boxes, so Quarto prints a callout inside
-- another one as a quote headed by its type name: an exercise in a `.grad-only`
-- callout got a stray "Exr" above it, and its solution a second "Solution"
-- (dds#130). A theorem-type or proof-type environment prints its own heading,
-- so inside a callout this drops the inner box and keeps the environment.
-- An inner callout with a title of its own, such as "Hint", stays, since the
-- title would be lost with the box.
-- Must run after the callouty-theorem and custom-callout filters, which make
-- both the inner and the outer boxes.

local environments = { Theorem = true, Proof = true }

-- How callouty-theorem starts the title of a proof-type box; in PDF it gives a
-- theorem-type box no title. Titles are matched by their start, so an author's
-- own title such as "Proof strategy" counts too, and loses its box and title.
local environment_titles = { "Solution", "Proof", "Remark" }

-- Inside a callout's content, a custom node is still its serialized Div:
-- one child Div per slot, holding that slot's blocks.
local function is_custom(block, types)
  return block ~= nil and block.t == "Div"
    and types[block.attributes["__quarto_custom_type"]] == true
end

local function repeats_environment_heading(title)
  if title == "" then
    return true
  end
  for _, label in ipairs(environment_titles) do
    if title:sub(1, #label) == label then
      return true
    end
  end
  return false
end

local function unbox(div)
  if not is_custom(div, { Callout = true }) then
    return nil
  end
  local body, title = nil, ""
  for _, slot in ipairs(div.content) do
    if #slot.content == 1 and is_custom(slot.content[1], environments) then
      body = slot.content
    else
      title = title .. pandoc.utils.stringify(slot)
    end
  end
  if body and repeats_environment_heading(title) then
    return body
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
