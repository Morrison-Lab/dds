# Project memory for dds

Working notes that agents found while writing chapters,
kept here so a later session does not have to learn them again.

## Writing chapters (2026-11-04)

Learned while writing the dl-experiments, applications and ethics chapters.

- Inline R cannot call `py$len(...)` or read a tensor's shape.
  Compute the value or the formatted string in Python, and read it with `py$name`.
- Pandoc parses only some labels as citation locators, such as section, chapter, figure, and page.
  Any other text prints outside the citation's brackets,
  so put it in braces:
  `[@key, {Table 4}]` (dds#29).
- `AUTHORING.md` makes a calculation shown in an example an exercise,
  so an example should rest on published figures.
  When a review asks for a worked example with a calculation,
  pose the calculation as an exercise (dds#145).
- Caption a table with the div form (`::: {#tbl-x}` around the chunk, caption last), not `tbl-cap`.
- In dds prose, lds is "the DATA 471 notes".
- gha `check-term-links` treats each blank-line paragraph as a passage,
  and learns terms from every page,
  so a new definition (such as "model card") can make it flag a sentence on another page.
- Pretraining a small MLP on half of optdigits gains nothing over training it fresh,
  so do not build a lesson on that comparison.
- Guard every claim in a figure's alt text with an `assert`;
  the Claude review asks for one.
- A thread with several chapters can run them through its one branch in turn:
  once its PR merges, restart the branch from main for the next chapter,
  rather than asking for extra branches (2026-11-04, dds#34 then dds#36).
- gpt-oss:120b on Ollama cloud misreads reshapes and R indexing of `py$` values;
  answer with the shape or value the render printed, then re-run it.
- Fetch the gha checkers fresh before a push; a scratch copy goes stale.
  check-definite-antecedents gained a bare-demonstrative rule ("Of these,", "That is")
  that a copy fetched hours earlier did not have (dds#36, 2026-11-04).
  The script is `check-definite-antecedents/check-definite-antecedents.py` in gha at `v3`.
- Before saying a term is undefined on lds, mds, pds or sds, search for its `def-` anchor (2026-11-04, dds#36).
  **Do:** grep the lds checkout and search the other sites for `def-<term>` first.
  **Don't:** answer a "link this term" finding from memory;
  mds defines `def-rank` and lds `def-reinforcement` (on anatomy.html).
  Mechanism: https://github.com/Morrison-Lab/ai-config/issues/4949

## Rendering and review pitfalls (2026-10-29 to 2026-12-22, dds#17 and dds#145)

- A matplotlib call that ends a chunk prints its return value, as `[<matplotlib...>]`, on the page and the slides.
  Draw inside a function, and set axis limits through `subplot_kw`.
  Assigning the value away, as in `_ = ax.plot(...)`, made later chunks print too.
- The web page ignores a pipe table's column widths,
  so a long one-word row label breaks in the middle of the word.
  Use a shorter label.
- When rebutting a review finding, quote the lines from a fresh read of the file, never from memory.
  On dds#21 the reviewer withdrew a misread finding once the rebuttal quoted both lines,
  and another rebuttal, written from memory, named the wrong div for a symbol and had to be edited.

## Torch crashes only inside R (2026-11-28, dds#66)

- R loads the system BLAS with global scope, and OpenBLAS 0.3.32 (Ubuntu 26.04 runners)
  exports `cblas_sgemm_batch` and the other batched GEMM names that torch's bundled MKL uses.
  A plain `import torch` inside R then binds to OpenBLAS, and `torch.bmm` segfaults at 0x170.
  The same code runs fine in a child Python process, so a reprex must run inside R's process.
  `tools/import_torch.py` imports torch with `RTLD_DEEPBIND`.
- To see which library provides a symbol in R's process,
  call `dladdr` through ctypes on `ctypes.CDLL(None)` before torch loads.
- Changing the BLAS changes trained numbers.
  Chaotic examples (the GAN on Old Faithful, the pixel-by-pixel RNN) can change their story, not just their digits,
  and only an `assert` stops the render; prose with no assert goes wrong silently.
  Diff the rendered text of every torch page against the published site after any change to the torch environment.
- Do not replace `builtins.print` in a page to copy output to the job log:
  reticulate's output capture then fails with `'NotImplementedError' object has no attribute 'write'`.
- A local render first needs `git submodule update --init latex-macros`;
  without it, the pre-render step stops before any page runs.
  A cloud container may also lack R's `rmarkdown`, and then the PR preview is the render check.
- The push hook runs `check-term-links`, which reads "percentage points" and "row reader" as defined terms.
  Mark such a line with `<!-- check-term-links: allow: <reason> -->`, as dds#74 does in `_grad-norms_sol.qmd`.
- Torch's thread count changes trained numbers, even with the CPU code paths capped at AVX2.
  The pixel RNN's largest gradient norm was 87.4, 69.9 and 120.6 at 1, 2 and 4 threads, and it matched across runs at one count.
  An ATen cap alone did not fix dds#74's failing assert.
  `tools/import_torch.py` now also calls `torch.set_num_threads(2)` (dds#72).
  That does not make machines agree: at 2 threads the runner reached 177 (dds#72 at cb20a12) and a cloud container 69.9.
  A plain venv with the same caps and thread count is useful for testing an assert's logic,
  but only the PR build tells what the runner trains, so write asserts and alt text that hold on both
  and read the build log's AssertionError line (about 220 lines from the end) before changing them.
  Before writing an assert from a preview, check that the preview was not frozen from an older render.
- In a cloud session the job-log download URL (`*.blob.core.windows.net`) is refused by the proxy.
  Read a log with `get_job_logs` and `return_content: true`; `tail_lines: 260` reached a knitr traceback.

## Merging tooling PRs (2026-11-28, dds#72)

- The ai-config merge hook does not count `tools/` as an infra path,
  so a PR that changes only `tools/`, `CLAUDE.md` and `.claude/` still needs Ezra's merge line or a card tap,
  even though this file's `CLAUDE.md` says tooling merges once clean.
  Report the PR FINAL to the coordinator instead of retrying the merge.

## Merging content PRs on a relayed merge line (2026-11-28, dds#60 and dds#62)

- **Do:** when Ezra's `mwc` line comes in a relay, run `skills/session-lock/scripts/ai-session.sh enable-mwc --id <session>` from inside the dds checkout (a `cd` in the same Bash call),
  and make the merge call while the session's working directory is that checkout.
  The merge hook looks for the marker under the current directory's git common dir.
  **Don't:** run it from `/home/user`, which is not a repository.
  The script then stops with "not inside a git repository",
  and a marker written elsewhere is not found.
- Before the merge, `check-pr-fully-clean.py` (in the plugin's `scripts/`) must exit 0 on the head.
  A notice annotation such as "SUBMODULES_TOKEN is empty" needs a PR comment starting `Annotation dispositions for head <sha7>:` first,
  then a rerun with `--annotations-read <check-run id>`.
- The cross-harness merge gate needs a live probe of every route in the same turn:
  `command -v` alone for agy, codex, cursor-agent, gemini and opencode,
  plus curl (not Python's urllib, which Cloudflare refuses with error 1010) to Ollama Cloud and to OpenCode Go and Zen.
  OpenCode Go needs an `x-opencode-session` header and a model from its `/zen/go/v1/models` list.
  Post the results on the PR as the waiver note before merging.
- A merge of `main` into the second of two PRs that edit the same list lines conflicts;
  keep both items in page order, render the page, and update the PR body in the same turn.

## Citing a book that has no DOI (dds#242 and dds#243, 2026-12-31)

- **Do:** check a new book's DOI before you cite it.
  When it has none, open a separate infrastructure PR first
  that adds the entry to `references.bib` and its key to `exclude-keys` in `check-bibliography-dois.yml`.
  **Don't:** add the key in the content PR, where `check-pr-concerns` refuses the workflow edit,
  or put the key alone in the first PR, where a reviewer rejects a key that matches no entry.
- `run-caller-checks.py` leaves out the sibling sites' terms,
  so its `check-term-links` reports false `stale-allow` errors and misses real findings.
  Point `TERM_LINKS_TERMS_DIRS` at clones of those sites to match CI.
- GitHub Pages publishes a preview some minutes after the build job ends.
  To read the pages before that, fetch `pr-preview/pr-<N>/` from the `gh-pages` branch.
