#' Pandoc's automatic identifier for a heading's text
#' (https://pandoc.org/MANUAL.html#extension-auto_identifiers):
#' drop formatting and punctuation other than `_`, `-` and `.`,
#' turn spaces into hyphens, lower-case, and drop everything before the
#' first letter.
#'
#' @param text The heading text, as written in the source.
#' @return The identifier.
pandoc_auto_id <- function(text) {
  id <- gsub("[`*]", "", text)
  id <- gsub("[^[:alnum:] _.-]", "", id)
  id <- tolower(gsub("\\s+", "-", trimws(id)))
  sub("^[^[:alpha:]]+", "", id)
}
