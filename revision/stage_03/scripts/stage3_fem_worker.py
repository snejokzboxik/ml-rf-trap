"""Windows-spawn-safe persistent FEM worker for Stage 3."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")

import atexit
import sys
import time
from pathlib import Path
from typing import Any

import gmsh

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fem_observables import evaluate_stage3_observables  # noqa: E402


def _cleanup_gmsh() -> None:
    try:
        if gmsh.isInitialized():
            gmsh.clear()
            gmsh.finalize()
    except Exception:
        pass


def init_worker() -> None:
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass
    if not gmsh.isInitialized():
        gmsh.initialize(argv=[], readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MaxNumThreads2D", 1)
    atexit.register(_cleanup_gmsh)


def execute_task(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    task_key = task["task_key"]
    payload = task["payload"]
    pid = os.getpid()
    try:
        res = evaluate_stage3_observables(
            payload["fem_displacements_m"],
            central_mesh_size_mm=float(task["mesh_mm"]),
            electrode_boundary_mesh_size_mm=float(payload.get("electrode_boundary_mesh_size_mm", 0.10)),
            outer_mesh_size_mm=float(payload.get("outer_mesh_size_mm", 2.0)),
            solver_mode=str(payload.get("solver_mode", "direct_splu")),
            keep_gmsh_alive=True,
        )
        return {
            "task_key": task_key,
            "ok": True,
            "worker_pid": pid,
            "runtime_seconds": float(time.perf_counter() - t0),
            "result": res,
        }
    except Exception as exc:
        return {
            "task_key": task_key,
            "ok": False,
            "worker_pid": pid,
            "runtime_seconds": float(time.perf_counter() - t0),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
