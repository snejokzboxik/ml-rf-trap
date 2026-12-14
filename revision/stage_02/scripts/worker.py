"""Windows-spawn-safe persistent worker process for Stage 2 parallel FEM."""

from __future__ import annotations

import os

# Must be set before importing numpy/scipy/skfem/gmsh to prevent BLAS/OpenMP oversubscription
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
import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fem_core import evaluate_fem_configuration, match_minima_optimal  # noqa: E402


def _cleanup_gmsh() -> None:
    try:
        if gmsh.isInitialized():
            gmsh.clear()
            gmsh.finalize()
    except Exception:
        pass


def init_worker() -> None:
    """Initialize persistent worker state (single-thread BLAS + one Gmsh session)."""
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
    """Execute one checkpointed task payload in a persistent worker."""
    t0 = time.perf_counter()
    task_key = task["task_key"]
    payload = task["payload"]
    task_type = payload.get("task_type", "fem_eval")
    pid = os.getpid()

    try:
        if task_type == "fem_eval":
            res = evaluate_fem_configuration(
                payload["fem_displacements_m"],
                central_mesh_size_mm=float(task["mesh_mm"]),
                electrode_boundary_mesh_size_mm=float(payload.get("electrode_boundary_mesh_size_mm", 0.10)),
                outer_mesh_size_mm=float(payload.get("outer_mesh_size_mm", 2.0)),
                mesh_size_min_m=payload.get("mesh_size_min_m"),
                mesh_size_max_m=payload.get("mesh_size_max_m"),
                solver_mode=str(payload.get("solver_mode", "auto")),
                compute_in_phase=bool(payload.get("compute_in_phase", True)),
                compute_opposite_phase=bool(payload.get("compute_opposite_phase", False)),
                extract_hessians=bool(payload.get("extract_hessians", False)),
                keep_gmsh_alive=True,
            )
            return {
                "task_key": task_key,
                "ok": True,
                "worker_pid": pid,
                "runtime_seconds": time.perf_counter() - t0,
                "result": res,
            }

        if task_type == "forward_consistency":
            res = evaluate_fem_configuration(
                payload["fem_displacements_m"],
                central_mesh_size_mm=float(task["mesh_mm"]),
                electrode_boundary_mesh_size_mm=float(payload.get("electrode_boundary_mesh_size_mm", 0.10)),
                outer_mesh_size_mm=float(payload.get("outer_mesh_size_mm", 2.0)),
                mesh_size_min_m=payload.get("mesh_size_min_m"),
                mesh_size_max_m=payload.get("mesh_size_max_m"),
                solver_mode=str(payload.get("solver_mode", "auto")),
                compute_in_phase=True,
                compute_opposite_phase=False,
                extract_hessians=False,
                keep_gmsh_alive=True,
            )
            in_ph = res.get("in_phase", {})
            if res.get("status") == "accepted" and len(in_ph.get("minima_m", [])) == 3:
                recomp = np.asarray(in_ph["minima_m"], dtype=float)
                if "true_minima_m" in payload:
                    true_m = np.asarray(payload["true_minima_m"], dtype=float)
                    res["match_vs_true"] = match_minima_optimal(true_m, recomp)
                if "noisy_minima_m" in payload:
                    noisy_m = np.asarray(payload["noisy_minima_m"], dtype=float)
                    res["match_vs_noisy"] = match_minima_optimal(noisy_m, recomp)
            return {
                "task_key": task_key,
                "ok": True,
                "worker_pid": pid,
                "runtime_seconds": time.perf_counter() - t0,
                "result": res,
            }

        raise ValueError(f"unsupported task_type: {task_type}")
    except Exception as exc:
        return {
            "task_key": task_key,
            "ok": False,
            "worker_pid": pid,
            "runtime_seconds": time.perf_counter() - t0,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
