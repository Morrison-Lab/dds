"""Import torch inside R's process so that torch uses its own BLAS.

R links the system BLAS (OpenBLAS on the CI runners) and loads it with
global symbol scope at startup.
Newer OpenBLAS releases export the batched GEMM symbols
(`cblas_sgemm_batch`, `cblas_sgemm_batch_strided`, `sgemm_batch_`)
under the same names as the MKL copy that torch bundles,
so a plain `import torch` binds torch's calls to OpenBLAS.
`torch.bmm` then segfaults at address 0x170, and the render stops
(Morrison-Lab/dds#66).
`RTLD_DEEPBIND` makes torch's libraries prefer their own symbols,
as they do when torch runs in a plain Python process.

MKL, oneDNN and torch's own ATen kernels each pick their code path from
the CPU, and the runners have AVX2 and AVX-512 CPUs,
so all three are capped at AVX2.
These settings must be in place before torch loads.

The number of threads changes the trained numbers too,
because each thread sums its own share of a batch.
On one CPU, the pixel-by-pixel RNN in `rnns.qmd` reached a largest
gradient norm of 87.4 with 1 thread, 69.9 with 2 and 120.6 with 4,
while two runs with the same count matched (dds#74).
Torch starts as many threads as the machine has cores,
so this file fixes the count at 2 after the import.
That removes one cause of change between machines, but not every cause:
with 2 threads, GitHub's runners reached 177 in dds#72's build,
where the CPU above reached 69.9.
So a page should assert only what holds across machines,
and take every trained number in its prose from inline code.

`tools/use-torch.R` runs this file once per page, before any chunk.
"""

import os
import sys

os.environ.setdefault("MKL_CBWR", "AVX2")
os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "avx2")

# RTLD_DEEPBIND and sys.getdlopenflags exist only on Linux (glibc).
# macOS two-level namespaces and Windows per-DLL imports already keep
# torch bound to its own libraries, so a plain import is enough there.
_deepbind = getattr(os, "RTLD_DEEPBIND", 0)
if _deepbind and hasattr(sys, "getdlopenflags"):
    _flags = sys.getdlopenflags()
    sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL | _deepbind)
    try:
        import torch
    finally:
        sys.setdlopenflags(_flags)
else:
    import torch

torch.set_num_threads(2)
