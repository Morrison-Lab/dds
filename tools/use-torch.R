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
  # DIAGNOSTIC (dds#66): skip asserts so the whole site renders once.
  Sys.setenv(PYTHONOPTIMIZE = "1")
  reticulate::py_require(c(packages, "torch"))
  reticulate::py_run_file(patch, local = TRUE)
  # DIAGNOSTIC (dds#66): R's BLAS, then torch loaded with RTLD_DEEPBIND.
  message("DIAG R BLAS: ", extSoftVersion()[["BLAS"]], " LAPACK: ", La_library())
  reticulate::py_run_file("../tools/diag_bmm.py", local = FALSE)
  # DIAGNOSTIC (dds#66): print a native traceback if a chunk crashes the process.
  reticulate::py_run_string(paste(
    "import faulthandler, sys, torch",
    "faulthandler.enable(file=sys.__stderr__, all_threads=True)",
    "print('torch', torch.__version__, torch.get_num_threads(),",
    "      torch.backends.cpu.get_cpu_capability(), file=sys.__stderr__)",
    "print(torch.__config__.parallel_info(), file=sys.__stderr__)",
    sep = "\n"
  ))
  invisible(NULL)
}
