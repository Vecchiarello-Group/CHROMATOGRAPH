# system_config.py
"""
system_config.py
----------------
Runtime environment, threading, DLL path, and module search path configuration
for the chromatography simulation codebase.

This module is imported for its side effects at application startup and must
be imported **before** `numpy`, `scipy`, `numba`, `sksundae`, or any simulation
submodules so environment variables and Windows DLL directories take effect
prior to native library initialization.

Startup Actions Performed
-------------------------
1. Fault Handler Activation : Enables Python's `faulthandler` to print C-level
                              tracebacks on segmentation faults or fatal native
                              library crashes (e.g., inside SUNDIALS/BLAS).
2. BLAS/OpenMP Thread Cap   : Sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
                              `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and
                              `NUMEXPR_NUM_THREADS` to `"1"` via
                              `os.environ.setdefault()` to prevent thread
                              oversubscription during SUNDIALS IDA solves and
                              keep benchmark timings deterministic.
3. Windows DLL Resolution   : On `win32`, prepends existing directories among
                              `<sys.prefix>/Library/bin`, `<sys.prefix>/Scripts`,
                              and `<sys.prefix>/bin` to `PATH` and registers
                              them via `os.add_dll_directory()` so un-activated
                              Conda environments can load native C/Fortran DLLs.
4. Sibling Path Registration: Appends the directory containing this file
                              (assumed to be `utils/`) to `sys.path` if not
                              already present.

Notes
-----
- Using `os.environ.setdefault()` allows users or job schedulers to override
  BLAS/OpenMP thread counts externally before launching Python.
- Numba's native `workqueue`/`tbb` thread pools (used by `prange` in
  `ph_residuals.py`) are governed separately by `NUMBA_NUM_THREADS` or
  `numba.set_num_threads()`, unless `NUMBA_THREADING_LAYER="omp"` is active.
"""

import faulthandler
import os
import sys

faulthandler.enable()

# Force BLAS/OpenMP libraries to run single-threaded to avoid oversubscription
# during IDA/SUNDIALS solves and ensure consistent performance profiling.
# (Must be set before importing numpy/scipy.)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

# --- WINDOWS DLL PATCH FOR UN-ACTIVATED CONDA ENVIRONMENTS ---
if sys.platform == "win32":
    # Dynamically resolve the active Python/Conda environment root
    env_root = sys.prefix

    critical_paths = [
        os.path.join(env_root, "Library", "bin"),
        os.path.join(env_root, "Scripts"),
        os.path.join(env_root, "bin"),
    ]

    existing_path_entries = {
        os.path.normcase(p) for p in os.environ.get("PATH", "").split(os.path.pathsep) if p
    }

    for path in critical_paths:
        if os.path.isdir(path):
            if os.path.normcase(path) not in existing_path_entries:
                os.environ["PATH"] = path + os.path.pathsep + os.environ.get("PATH", "")
                existing_path_entries.add(os.path.normcase(path))
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(path)

# Ensure sibling modules in utils/ can be resolved
utils_dir = os.path.dirname(os.path.abspath(__file__))
if utils_dir not in sys.path:
    sys.path.append(utils_dir)