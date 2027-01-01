# CLAUDE.md --- dds (CSCI 481 Deep Learning notes)

The repo-wide instructions for every agent are in
[`.github/copilot-instructions.md`](.github/copilot-instructions.md),
with file-scoped ones in `.github/instructions/`;
the course's lecture conventions are in [`AUTHORING.md`](AUTHORING.md).
Read all three before changing anything under `chapters/`.
Working notes from earlier sessions, such as chapter-writing pitfalls, are in [`.claude/project-memory.md`](.claude/project-memory.md).

## Project Overview

This is a Quarto website of lecture notes for CSCI 481/581, Deep Learning,
taught by Ezra Morrison at Western Washington University in Spring 2027
(stacked: undergraduate and graduate sections meet together, as of 2026-12-19).
The course follows the module sequence of Brian Hutchinson's CSCI 481/581,
whose labs, project and lectures may be adapted with credit (his permission, per Ezra, 2026-10-22).
It is taught live from these notes, not flipped.
It builds on DATA 371/471:
link to [lds](https://morrison-lab.github.io/lds/), the notes for that course, for anything lds defines,
rather than defining it again (ai-config `course-sequence.md`).

Content lives in `.qmd` files under `chapters/`; chapters include subfiles from `chapters/_subfiles/`.
Pages execute Python (PyTorch) through R's `reticulate`, inside knitr.

| Repository | Holds |
| --- | --- |
| `Morrison-Lab/dds` (here) | The course notes website |
| `Morrison-Lab/csci481` | The course logistics website: syllabus, calendar (moved out of dds, dds#100) |
| `Morrison-Lab/dlg` | Homework, exams, solutions --- whoever wrote them |
| `Morrison-Lab/mlr` | Copyrighted material, large files, past offerings' originals |

This repository is public, like the lab's other notes sites;
`dlg` and `mlr` stay private (Ezra, 2026-10-22).
This repository is what students read,
so **nothing that reveals an answer to a graded item belongs in it**.
Before writing an exercise or solution, check it against all of `dlg`, not only the graded items.
**Student records** (gradebooks, rosters, submissions) belong in none of these repositories.

Brian Hutchinson's video lectures sit behind a login that his site asks not be shared,
and this site is served by Pages,
so never link the videos or name the login here.

## Structure

- `chapters/` --- the Quarto pages, the source of truth.
- `chapters/_subfiles/<chapter>/` --- the units each chapter includes, one div per file.
- `chapters/data/` --- local copies of datasets pages use, each listed under its page's `resources:`.
- `data/` --- planning data that no page renders:
  `coverage.csv` compares these notes with three textbooks and two Stanford courses, one row per topic,
  with a decision for each topic
  (`covered`, `covered-elsewhere`, `add`, `link`, or `leave-out`; dds#48).
  Update a topic's row when a page starts or stops covering it.
  `sources.csv` records each of those works, its license, and the pages that link it.
- `chapters/outtakes/` --- removed content kept for reuse:
  move good content there rather than deleting it,
  as a `_`-prefixed subfile, and leave its include disabled where it used to be,
  escaped as well as commented out: `<!-- {{</* include outtakes/_name.qmd */>}} -->`.
- `tools/` --- the checkers (`check_site.py` and `check_code_examples.py`), the dependency-graph builder,
  their self-tests in `tools/tests/`,
  and the `pre-render` scripts:
  `install-extensions.py`, with its helpers in `install_extensions/`, fetches the `custom-callout` extension at a pinned commit,
  since a committed copy would have to ship the text of its license, the AGPL
  (`.github/workflows/sync-site-scaffolding.yml` copies the script from [`Morrison-Lab/qwt`](https://github.com/Morrison-Lab/qwt), so edit it there),
  `skip-pdf-in-previews.py` drops the PDF format from a pull request's preview
  and links each page to its handout (Quarto stops linking it once the format is gone),
  `set-mtimes-from-git.py` makes `date: last-modified` show a page's last commit,
  `build_math_macros.py` turns the shared math macros into header files,
  and `provision-python.R` has reticulate fetch Python before any page loads.
  `use-torch.R` is sourced by each page that uses PyTorch, from its setup chunk,
  imports torch through `import_torch.py`,
  which keeps R's system BLAS from replacing torch's own (dds#66),
  and applies `reticulate_logging_patch.py`.
  `module-table.R`, with `page-headings.R` and `pandoc-auto-id.R`,
  builds each module overview page's tables from `chapters/_modules.yml`.
- `filters/` --- Lua filters:
  `unlink-pages.lua` (PDF only) turns links to other pages into text, since each handout is shared on its own;
  `rule-table-rows.lua` (PDF only) rules the rows of a `.ruled-rows` table;
  `pdf-figure-alt.lua` (PDF only) keeps each figure's alt text in the tagged PDF;
  `table-header-links.lua` (PDF only) leaves a link in a table header clickable but without a footnote;
  `unbox-nested-theorems.lua` (PDF only) drops the box of a theorem-type or proof-type environment,
  such as an exercise or solution, inside another callout, which Quarto would otherwise head with a stray "Exr";
  `section-slide-break.lua` (`revealjs` only) gives each level 1 header its own slide;
  `strip-html-comments.lua` keeps HTML comments out of the served page;
  `watch-callouts.lua` gives the "Watch" and "Read" callouts their ids.
- `_extensions/` --- vendored Quarto extensions; do not review or modify them here.
  Of [`Morrison-Lab/qwx`](https://github.com/Morrison-Lab/qwx), `_quarto.yml` runs two filters:
  `cross-site-xrefs.lua` turns `[Adam](@vcods:def-adam)` into a link to that id on another of the lab's sites,
  and `a11y.lua` (with `a11y.css` and `a11y.js`) makes folded callouts work from the keyboard,
  underlines links in text and raises the contrast of page labels on web pages.
- `offwhite.scss`, `theme-picker.html`, `anchor-landing.html`, `anchor-index.py` --- vendored from qwt by the same workflow.
  The first two make the theme menu and its two tinted palettes.
  Site-specific colors go in `custom.scss`.
  `anchor-landing.html` keeps the reader's place while a page loads
  and follows a link to an id that has moved to another page.
  It looks the id up in `_site/anchor-index.json`, which the `post-render` step `anchor-index.py` writes.
- `latex-macros/` --- the [`Morrison-Lab/macros`](https://github.com/Morrison-Lab/macros) submodule,
  loaded on every page in every format.
  Prefer a macro wherever one names the concept.
  Never write a bare `\exp`; write `\expf{...}` or `\expt` with your own delimiters.

## Build & Test Commands

```bash
git submodule update --init latex-macros
quarto render chapters/<chapter>.qmd --to html
quarto render                     # all formats in ONE pass; never split by format
python3 tools/check_site.py
# every gha check the workflows call, with this repository's settings;
# needs a clone of Morrison-Lab/gha beside this one (pull it first)
python3 ../gha/content-checks/run-caller-checks.py
for t in tools/tests/test_*.py; do python3 "$t"; done
typos path/to/changed/files
```

Render all formats in one pass:
each render prunes the supporting files of the formats it is not producing,
so separate per-format renders leave all but the last without their CSS and JavaScript.

Every executed chunk must run in seconds on a CPU, since CI has no GPU (`AUTHORING.md`).
Rendering needs R with `knitr`, `rmarkdown` and `reticulate`;
a page declares its Python packages with `reticulate::py_require()`.
The PDF handouts need a LaTeX toolchain (`quarto install tinytex`) and `rsvg-convert`.
The PDF build stops at a character that its fonts lack, instead of leaving a blank.
Quarto then names a `.log` file next to the page, whose "Missing character" line gives the character.
Use math for a Greek letter or other symbol, or map the character in the `newunicodechar` block in `_quarto-website.yml`.
In a cloud session the SessionStart hook `.claude/hooks/render-toolchain.sh` installs these
(see [`.claude/render-toolchain.md`](.claude/render-toolchain.md)).

## Pre-Commit Checklist (MANDATORY)

1. Render each parent chapter whose subfiles you edited, to HTML,
   and to PDF when the change affects the handout, and fix every warning.
2. Open the rendered output and check that code output, numbers, tables and figures say what the prose says.
3. Run `typos` on the changed files.
4. Commit only after all of these pass.

CI is not the test.

## Key Conventions

- Never type or fake output: a number in the prose comes from inline code.
- Lectures are exercise and solution pairs, with a slide break between them.
- One term per definition div.
- `{{< slidebreak >}}` rather than `---`.
- Every page names a distinct `output-file` per format,
  and a deck's ends in `-slides.html`.
- A new page goes in the `render:` list, the navbar and the sidebar of `_quarto-website.yml`,
  and in its module in `chapters/_modules.yml`, mapped to the sections of *Deep Learning* it covers.
  Modules follow the book's chapters; each has an overview page, `chapters/module-<key>.qmd`,
  whose tables `tools/module-table.R` builds from that file.
  A renamed or added level-1 heading on a lecture page needs the same update, or the module page's render fails.
  A new module page also needs a line in `incremental-page-dependencies` in `preview.yml` and in `page-dependencies` in `publish.yml`,
  so that it runs again when a chapter changes.

`tools/check_site.py` enforces the output-file, deck-naming and render-list rules on a full render.

## Pull Requests

- Workflow and other infrastructure changes go in their own PRs, never mixed with lecture content.
- Merging `main` into any PR branch is always allowed.
- Ezra merges content; tooling and configuration merge once clean.

## CI

The workflows call reusable workflows in [`Morrison-Lab/gha`](https://github.com/Morrison-Lab/gha);
[`.claude/ci-workflows.md`](.claude/ci-workflows.md) describes them.

## Cross-project agent rules (ai-config)

This repository follows the maintainer's cross-project agent rules in
[Morrison-Lab/ai-config](https://github.com/Morrison-Lab/ai-config).
If your harness has not already loaded them (Claude Code loads them through
the ai-config plugin), read
[AGENTS.md](https://github.com/Morrison-Lab/ai-config/blob/main/AGENTS.md)
before starting work, and follow it alongside this file.
This file's own instructions add to those rules, and win only where they are
more specific.
