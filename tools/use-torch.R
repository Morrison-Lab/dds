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
    "def _diag(m): print('DIAG', m, flush=True, file=sys.__stderr__)",
    "_g = torch.Generator().manual_seed(0)",
    "_q = torch.randn(1000, 1, 512, generator=_g); _diag('a randn q')",
    "_k = torch.randn(1000, 64, 512, generator=_g); _diag('b randn k')",
    "_kt = _k.transpose(1, 2); _diag('c transpose')",
    "_p = torch.bmm(_q, _kt); _diag('d bmm')",
    "_p = _q @ _kt; _diag('e matmul')",
    "_s = torch.softmax(_p.squeeze(1), dim=1); _diag('f softmax')",
    "_diag(('g', _s.max(dim=1).values.mean().item()))",
    sep = "\n"
  ))
  invisible(NULL)
}
