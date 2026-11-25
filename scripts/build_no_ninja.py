"""Build the extension with torch's setuptools compiler instead of ninja.

Some sandboxed Windows environments block ninja's second child process, so the
CUDA build hangs after the first ``cl.exe``. This entry point keeps the same
``setup.py`` flags but forces torch's distutils backend, which compiles the
translation units serially. Extra arguments are forwarded to ``build_ext``,
for example ``--force`` to ignore the object cache (distutils does not track
header dependencies).

Usage:
    python scripts/build_no_ninja.py [--force]
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.argv = ["setup.py", "build_ext", "--inplace", *sys.argv[1:]]

# torch resolves CUDA_HOME when it is imported, and setup.py only runs after
# that, so pin the requested toolkit first.
_requested = os.environ.get("DANDAN_CUDA_HOME") or os.environ.get("CUDA_HOME")
if _requested:
    os.environ["CUDA_HOME"] = _requested
    os.environ["CUDA_PATH"] = _requested
    os.environ["PATH"] = str(Path(_requested) / "bin") + os.pathsep + os.environ.get("PATH", "")

import torch.utils.cpp_extension as cpp_extension  # noqa: E402

_Base = cpp_extension.BuildExtension


class NoNinjaBuildExtension(_Base):
    def __init__(self, *args, **kwargs):
        kwargs["use_ninja"] = False
        super().__init__(*args, **kwargs)


cpp_extension.BuildExtension = NoNinjaBuildExtension
runpy.run_path(str(ROOT / "setup.py"), run_name="__main__")
