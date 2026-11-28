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

MKL and oneDNN pick their code path from the CPU, and the runners have
AVX2 and AVX-512 CPUs, so the same seed can train to different numbers.
Capping both at AVX2 keeps a page's numbers the same on either kind.
Both settings must be in place before torch loads.

`tools/use-torch.R` runs this file once per page, before any chunk.
"""

import os
import sys

os.environ.setdefault("MKL_CBWR", "AVX2")
os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")

_flags = sys.getdlopenflags()
sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL | os.RTLD_DEEPBIND)
try:
    import torch  # noqa: F401
finally:
    sys.setdlopenflags(_flags)
