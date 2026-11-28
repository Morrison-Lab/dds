# DIAGNOSTIC (dds#66): find which loaded library already exports the BLAS
# batch symbols before torch loads, then import torch with RTLD_DEEPBIND so
# it binds its own MKL copies, and run the crashing bmm in this process.
import ctypes
import os
import sys

err = sys.__stderr__


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


_libdl = ctypes.CDLL(None)
_libdl.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]

for sym in ["cblas_sgemm_batch", "cblas_sgemm_batch_strided",
            "sgemm_batch_", "cblas_sgemm", "sgemm_", "mkl_blas_sgemm"]:
    try:
        addr = ctypes.cast(getattr(_libdl, sym), ctypes.c_void_p).value
    except AttributeError:
        print("DIAG sym", sym, "absent", file=err, flush=True)
        continue
    info = _DlInfo()
    _libdl.dladdr(addr, ctypes.byref(info))
    print("DIAG sym", sym, "from", info.dli_fname, file=err, flush=True)

sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL | os.RTLD_DEEPBIND)
import torch  # noqa: E402

g = torch.Generator().manual_seed(0)
q = torch.randn(1000, 1, 512, generator=g)
k = torch.randn(1000, 64, 512, generator=g)
print("DIAG deepbind bmm start", file=err, flush=True)
torch.bmm(q, k.transpose(1, 2))
print("DIAG deepbind bmm ok", file=err, flush=True)
print("DIAG optimize flag", sys.flags.optimize, file=err, flush=True)

import builtins  # noqa: E402

_print = builtins.print


def _tee_print(*args, **kwargs):
    # Echo every chunk's print to the job log as well.
    _print(*args, **kwargs)
    if kwargs.get("file") is None:
        _print("DIAG print:", *args, file=err, flush=True)


builtins.print = _tee_print
