#' Write a module overview page's body: the book chapters the module follows,
#' with links to the book's free online edition,
#' then one section per lecture page, with a table mapping each of the page's
#' level-1 sections to the sections of *Deep Learning*
#' (Goodfellow, Bengio and Courville, 2016) that it covers.
#'
#' The mapping lives in `chapters/_modules.yml`.
#' The function stops when a mapped heading is missing from its page
#' or a page heading is not mapped,
#' so the mapping cannot drift from the pages without failing the render.
#'
#' Call it from a chunk with `#| output: asis`, from a page in `chapters/`,
#' after sourcing `tools/page-headings.R` and `tools/pandoc-auto-id.R`,
#' which it uses to read each lecture page's headings.
#'
#' @param module The module's key under `modules:` in `_modules.yml`.
#' @param map_file The mapping file, relative to the calling page.
#' @return Markdown text, invisibly; it is also written with `cat()`.
module_table <- function(module, map_file = "_modules.yml") {
  map <- yaml::read_yaml(map_file)
  mod <- map$modules[[module]]
  if (is.null(mod)) stop("no module '", module, "' in ", map_file)

  book_link <- function(key) {
    chapter <- sub("\\..*", "", key)
    ch <- map$chapters[[chapter]]
    if (is.null(ch)) stop("no chapter ", chapter, " in ", map_file)
    if (key == chapter) {
      return(sprintf("[Chapter %s, %s](%s)", key, ch$title, ch$url))
    }
    title <- map$sections[[key]]
    if (is.null(title)) stop("no section ", key, " in ", map_file)
    sprintf("[%s %s](%s)", key, title, ch$url)
  }

  chapter_items <- vapply(
    mod$chapters,
    function(ch) {
      info <- map$chapters[[ch]]
      if (is.null(info)) stop("no chapter ", ch, " in ", map_file)
      sprintf("- Chapter %s, [%s](%s)", ch, info$title, info$url)
    },
    character(1)
  )
  out <- c(
    "The book's main chapters for this module",
    "(the tables also link sections of other chapters",
    "where a lecture section draws on them):",
    "",
    chapter_items,
    ""
  )

  for (page in names(mod$pages)) {
    file <- paste0(page, ".qmd")
    headings <- page_headings(file)
    mapped <- mod$pages[[page]]
    missing <- setdiff(names(mapped), headings$title)
    if (length(missing)) {
      stop(
        file, " has no level-1 heading ",
        paste0("'", missing, "'", collapse = ", "), "; update ", map_file
      )
    }
    unmapped <- setdiff(headings$title, c(names(mapped), map$skip))
    if (length(unmapped)) {
      stop(
        file, " heading ", paste0("'", unmapped, "'", collapse = ", "),
        " is not mapped in ", map_file
      )
    }

    rows <- vapply(
      names(mapped),
      function(title) {
        id <- headings$id[match(title, headings$title)]
        keys <- unlist(mapped[[title]])
        book <- if (length(keys)) {
          paste(vapply(keys, book_link, character(1)), collapse = "; ")
        } else {
          "Not in the book"
        }
        sprintf("| [%s](%s#%s) | %s |", title, file, id, book)
      },
      character(1)
    )
    page_title <- rmarkdown::yaml_front_matter(file)$title
    out <- c(
      out,
      paste("#", page_title),
      "",
      sprintf("Lecture page: [%s](%s)", page_title, file),
      "",
      "| Lecture section | Book section |",
      "|:---|:---|",
      rows,
      ""
    )
  }
  cat(out, sep = "\n")
  invisible(out)
}
