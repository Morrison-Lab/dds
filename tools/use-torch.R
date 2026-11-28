# Set up a page whose Python chunks use PyTorch.
#
# A page sources this file from its first R chunk, after attaching reticulate,
# then calls use_torch() with its other Python packages.
# use_torch() declares torch along with those packages,
# then imports torch through tools/import_torch.py,
# without which torch's batched matrix products use R's system BLAS
# and crash the render (that file says why),
# and which fixes torch's CPU code paths and thread count
# so that a page's trained numbers vary less between machines,
# then applies tools/reticulate_logging_patch.py,
# without which every Python chunk after `import torch`
# fails in reticulate's output capture (that file says why).
use_torch <- function(
  packages = character(),
  patch = "../tools/reticulate_logging_patch.py",
  importer = "../tools/import_torch.py"
) {
  reticulate::py_require(c(packages, "torch"))
  reticulate::py_run_file(importer, local = TRUE)
  reticulate::py_run_file(patch, local = TRUE)
  invisible(NULL)
}
