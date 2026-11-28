# DIAGNOSTIC (dds#66): run the crashing batched matmul in child processes,
# one variant each, and report each child's exit code.
import subprocess
import sys

SETUP = """
import torch
g = torch.Generator().manual_seed(0)
q = torch.randn(1000, 1, 512, generator=g)
k = torch.randn(1000, 64, 512, generator=g)
kt = k.transpose(1, 2)
"""

VARIANTS = {
    "plain": "torch.bmm(q, kt)",
    "contiguous": "torch.bmm(q, kt.contiguous())",
    "mkldnn_off": "torch.backends.mkldnn.enabled = False; torch.bmm(q, kt)",
    "one_thread": "torch.set_num_threads(1); torch.bmm(q, kt)",
    "small_batch": "torch.bmm(q[:10], kt[:10])",
    "loop_mm": "[q[i] @ kt[i] for i in range(1000)]",
    "einsum": "torch.einsum('bij,bjk->bik', q, kt)",
    "float64": "torch.bmm(q.double(), kt.double())",
}

for name, code in VARIANTS.items():
    result = subprocess.run(
        [sys.executable, "-c", SETUP + code + "\nprint('ok')"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    print("DIAG variant", name, "exit", result.returncode,
          result.stdout.strip()[-20:], flush=True, file=sys.__stderr__)
