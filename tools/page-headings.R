#' The level-1 headings of a `.qmd` page, outside its front matter and code,
#' with the id Pandoc gives each (an explicit `{#id}` or the automatic one,
#' from `pandoc_auto_id()` in `tools/pandoc-auto-id.R`).
#'
#' @param file Path to the page.
#' @return A data frame with columns `title` and `id`.
page_headings <- function(file) {
  lines <- readLines(file, warn = FALSE)
  if (length(lines) && lines[[1]] == "---") {
    yaml_end <- which(lines == "---")[[2]]
    lines <- lines[-seq_len(yaml_end)]
  }
  fence <- grepl("^\\s*```", lines)
  in_code <- cumsum(fence) %% 2 == 1
  heads <- sub("^# ", "", lines[!in_code & grepl("^# ", lines)])

  titles <- trimws(sub("\\s*\\{[^}]*\\}\\s*$", "", heads))
  id_re <- "^.*\\{[^}]*#([^ }]+)[^}]*\\}\\s*$"
  explicit <- ifelse(grepl(id_re, heads), sub(id_re, "\\1", heads), NA)
  ids <- ifelse(is.na(explicit), pandoc_auto_id(titles), explicit)
  data.frame(title = titles, id = ids)
}
