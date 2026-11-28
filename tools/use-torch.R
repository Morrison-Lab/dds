# Set up a page whose Python chunks use PyTorch.
#
# A page sources this file from its first R chunk, after attaching reticulate,
# then calls use_torch() with its other Python packages.
# use_torch() declares torch along with those packages,
# then applies tools/reticulate_logging_patch.py,
# without which every Python chunk after `import torch`
# fails in reticulate's output capture (that file says why).
use_torch <- function(
  packages = character(),
  patch = "../tools/reticulate_logging_patch.py"
) {
  reticulate::py_require(c(packages, "torch"))
  reticulate::py_run_file(patch, local = TRUE)
  # DIAGNOSTIC (dds#66): print a native traceback if a chunk crashes the process.
  reticulate::py_run_string(paste(
    "import faulthandler, sys, torch",
    "faulthandler.enable(file=sys.__stderr__, all_threads=True)",
    "print('torch', torch.__version__, torch.get_num_threads(),",
    "      torch.backends.cpu.get_cpu_capability(), file=sys.__stderr__)",
    "print(torch.__config__.parallel_info(), file=sys.__stderr__)",
    "torch.set_num_threads(1)  # TEST (dds#66): does one intra-op thread avoid the crash?",
    sep = "\n"
  ))
  invisible(NULL)
}
