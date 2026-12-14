"""Hardware inspection, numerical verification, worker-count benchmark, and crash-recovery pilot."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")

import concurrent.futures
import csv
import importlib
import json
import multiprocessing as mp
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from checkpoint_db import CheckpointDB, make_task_key  # noqa: E402
from fem_core import evaluate_fem_configuration, match_minima_optimal  # noqa: E402
from worker import init_worker  # noqa: E402


STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent


def collect_hardware_env() -> dict[str, Any]:
    """Record OS, CPU, RAM, disk, package versions, and BLAS/OpenMP configuration."""
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(str(REPO_ROOT))
    cpu_name = platform.processor()
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            cpu_name = out
    except Exception:
        pass

    pkgs = [
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "matplotlib",
        "gmsh",
        "skfem",
        "sklearn",
        "joblib",
        "pyamg",
        "psutil",
        "pytest",
        "threadpoolctl",
    ]
    versions: dict[str, str] = {}
    for p in pkgs:
        try:
            m = importlib.import_module(p)
            versions[p] = str(getattr(m, "__version__", "installed"))
        except Exception:
            versions[p] = "missing"

    blas_info = []
    try:
        import threadpoolctl

        blas_info = threadpoolctl.threadpool_info()
    except Exception:
        pass

    env_info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu_model": cpu_name,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(mem.total / (1024**3), 3),
        "available_ram_gb": round(mem.available / (1024**3), 3),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "package_versions": versions,
        "threadpool_info": blas_info,
        "thread_env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    return env_info


def _bench_worker_task(args: tuple[list[list[float]], float, str]) -> dict[str, Any]:
    fem, h_mm, solver_mode = args
    return evaluate_fem_configuration(
        fem,
        central_mesh_size_mm=h_mm,
        solver_mode=solver_mode,
        keep_gmsh_alive=True,
    )


def verify_numerical_equivalence(df_sample: pd.DataFrame) -> dict[str, Any]:
    """Verify Stage 2 fem_core vs stored dataset (h=0.500) and direct_splu vs amg_cg (h=0.025)."""
    diffs_500 = []
    for idx in range(5):
        r = df_sample.iloc[idx]
        fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
        orig = np.array([[float(r[f"min{k}_x_m"]), float(r[f"min{k}_y_m"])] for k in range(1, 4)])
        res = evaluate_fem_configuration(
            fem,
            central_mesh_size_mm=0.50,
            electrode_boundary_mesh_size_mm=0.50,
            outer_mesh_size_mm=2.0,
            mesh_size_min_m=250.0e-6,
            mesh_size_max_m=2.0e-3,
            keep_gmsh_alive=True,
        )
        pts = np.array(res["in_phase"]["minima_m"], dtype=float)
        m = match_minima_optimal(orig, pts)
        diffs_500.append(m["max_um"])

    # Compare direct_splu vs amg_cg at h=0.025 mm on row 0
    r0 = df_sample.iloc[0]
    fem0 = [[float(r0[f"f{k}_dx_m"]), float(r0[f"f{k}_dy_m"])] for k in range(1, 5)]
    res_lu = evaluate_fem_configuration(fem0, central_mesh_size_mm=0.025, solver_mode="direct_splu", keep_gmsh_alive=True)
    res_amg = evaluate_fem_configuration(fem0, central_mesh_size_mm=0.025, solver_mode="amg_cg", keep_gmsh_alive=True)
    pts_lu = np.array(res_lu["in_phase"]["minima_m"], dtype=float)
    pts_amg = np.array(res_amg["in_phase"]["minima_m"], dtype=float)
    m_solver = match_minima_optimal(pts_lu, pts_amg)

    return {
        "h0500_vs_csv_max_diff_um": float(max(diffs_500)),
        "h0500_diffs_um": diffs_500,
        "h0025_splu_vs_amg_cg": {
            "max_minima_diff_um": m_solver["max_um"],
            "splu_total_s": res_lu["t_total_s"],
            "splu_fac_s": res_lu["t_factor_s"],
            "splu_solve_s": res_lu["t_solve_s"],
            "splu_rss_mb": res_lu["peak_rss_mb"],
            "splu_rel_res": res_lu["in_phase"]["relative_free_residual"],
            "amg_total_s": res_amg["t_total_s"],
            "amg_fac_s": res_amg["t_factor_s"],
            "amg_solve_s": res_amg["t_solve_s"],
            "amg_rss_mb": res_amg["peak_rss_mb"],
            "amg_rel_res": res_amg["in_phase"]["relative_free_residual"],
        },
    }


def run_pool_benchmark(
    fems: list[list[list[float]]],
    h_mm: float,
    workers: int,
    solver_mode: str,
) -> dict[str, Any]:
    """Benchmark a persistent spawn ProcessPool on `len(fems)` configurations."""
    ctx = mp.get_context("spawn")
    tasks = [(fem, h_mm, solver_mode) for fem in fems]
    t0 = time.perf_counter()
    psutil.cpu_percent(interval=None)
    results = []
    max_sys_ram_pct = psutil.virtual_memory().percent

    if workers == 1:
        init_worker()
        for t in tasks:
            results.append(_bench_worker_task(t))
            max_sys_ram_pct = max(max_sys_ram_pct, psutil.virtual_memory().percent)
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=init_worker,
        ) as pool:
            futs = [pool.submit(_bench_worker_task, t) for t in tasks]
            for f in concurrent.futures.as_completed(futs):
                results.append(f.result())
                max_sys_ram_pct = max(max_sys_ram_pct, psutil.virtual_memory().percent)

    wall_s = time.perf_counter() - t0
    cpu_pct = psutil.cpu_percent(interval=None)
    n = len(results)
    return {
        "h_mm": h_mm,
        "solver_mode": solver_mode,
        "workers": workers,
        "n_configs": n,
        "wall_seconds": round(wall_s, 3),
        "throughput_configs_per_min": round(60.0 * n / wall_s, 2),
        "avg_total_s_per_config": round(float(np.mean([r["t_total_s"] for r in results])), 3),
        "avg_mesh_s": round(float(np.mean([r["t_mesh_s"] for r in results])), 3),
        "avg_assemble_s": round(float(np.mean([r["t_assemble_s"] for r in results])), 3),
        "avg_factor_s": round(float(np.mean([r["t_factor_s"] for r in results])), 3),
        "avg_solve_s": round(float(np.mean([r["t_solve_s"] for r in results])), 3),
        "avg_minima_s": round(float(np.mean([r["t_minima_s"] for r in results])), 3),
        "avg_nodes": int(round(np.mean([r["node_count"] for r in results]))),
        "avg_tris": int(round(np.mean([r["triangle_count"] for r in results]))),
        "peak_worker_rss_mb": round(float(np.max([r["peak_rss_mb"] for r in results])), 1),
        "max_system_ram_pct": round(float(max_sys_ram_pct), 1),
        "cpu_utilization_pct": round(float(cpu_pct), 1),
    }


def run_crash_recovery_pilot(df_sample: pd.DataFrame) -> dict[str, Any]:
    """Run 12-task pilot, force-kill mid-run, resume, and verify exact recovery."""
    pilot_db = STAGE2_DIR / "checkpoints" / "pilot_crash_test.sqlite"
    pilot_prog = STAGE2_DIR / "logs" / "pilot_progress.json"
    pilot_log = STAGE2_DIR / "logs" / "pilot_campaign.log"
    for p in (pilot_db, pilot_prog, pilot_log):
        if p.exists():
            p.unlink()
    for suf in ("-wal", "-shm"):
        sp = Path(str(pilot_db) + suf)
        if sp.exists():
            sp.unlink()

    exp_id = "pilot_crash_test"
    tasks = []
    for idx in range(12):
        r = df_sample.iloc[idx]
        sid = int(r["sample_id"])
        fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
        tasks.append(
            {
                "experiment_id": exp_id,
                "config_id": sid,
                "mesh_mm": 0.10,
                "drive_mode": "in_phase",
                "payload": {"task_type": "fem_eval", "fem_displacements_m": fem, "solver_mode": "auto"},
            }
        )

    with CheckpointDB(pilot_db) as db:
        inserted = db.register_tasks(tasks)

    # Launch run_campaign.py subprocess and terminate mid-run after >=4 completions
    cmd = [
        sys.executable,
        str(STAGE2_DIR / "scripts" / "run_campaign.py"),
        "--db",
        str(pilot_db),
        "--progress-json",
        str(pilot_prog),
        "--log-file",
        str(pilot_log),
        "--experiment",
        exp_id,
        "--workers",
        "3",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    completed_before_kill = 0
    while proc.poll() is None:
        time.sleep(0.5)
        if pilot_prog.exists():
            try:
                p_data = json.loads(pilot_prog.read_text(encoding="utf-8"))
                completed_before_kill = int(p_data.get("overall", {}).get("completed", 0))
                if completed_before_kill >= 5:
                    try:
                        parent = psutil.Process(proc.pid)
                        for ch in parent.children(recursive=True):
                            ch.kill()
                        parent.kill()
                    except Exception:
                        proc.kill()
                    proc.wait(timeout=10)
                    break
            except Exception:
                pass
        if time.perf_counter() - t0 > 60.0:
            proc.kill()
            break

    # Inspect interrupted DB state before resume
    with CheckpointDB(pilot_db) as db:
        pre_summary = db.get_summary_by_experiment().get(exp_id, {})

    # Re-register identical tasks (must insert 0 duplicates) and resume
    with CheckpointDB(pilot_db) as db:
        dup_inserted = db.register_tasks(tasks)

    res_cmd = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)

    with CheckpointDB(pilot_db) as db:
        post_summary = db.get_summary_by_experiment().get(exp_id, {})
        completed_rows = db.get_completed_results(exp_id)
        unique_keys = {r["task_key"] for r in completed_rows}

    # Verify numerical accuracy of recovered rows against direct run on first 2
    max_diff_um = 0.0
    for r_row in completed_rows[:2]:
        fem = r_row["payload"]["fem_displacements_m"]
        direct = evaluate_fem_configuration(fem, central_mesh_size_mm=0.10, keep_gmsh_alive=True)
        m = match_minima_optimal(
            np.array(r_row["result"]["in_phase"]["minima_m"]),
            np.array(direct["in_phase"]["minima_m"]),
        )
        max_diff_um = max(max_diff_um, m["max_um"])

    report = {
        "inserted_initial": inserted,
        "completed_before_forced_kill": completed_before_kill,
        "pre_resume_summary": pre_summary,
        "duplicate_register_inserted": dup_inserted,
        "post_resume_summary": post_summary,
        "unique_completed_keys": len(unique_keys),
        "recovered_vs_fresh_max_diff_um": max_diff_um,
        "resume_passed": (
            post_summary.get("completed") == 12
            and len(unique_keys) == 12
            and dup_inserted == 0
            and pre_summary.get("running", 0) >= 1
            and max_diff_um < 1.0e-6
        ),
    }
    return report


def main() -> int:
    pilot_only = "--pilot-only" in sys.argv
    df = pd.read_csv(
        REPO_ROOT / "validation_results" / "generated_dataset_merged_51974" / "synthetic_clean_ml.csv",
        nrows=20,
    )
    if pilot_only:
        print("=== Pilot & Forced Crash-Recovery Test ===", flush=True)
        crash_rep = run_crash_recovery_pilot(df)
        (STAGE2_DIR / "logs" / "crash_recovery_test.json").write_text(
            json.dumps(crash_rep, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(crash_rep, indent=2), flush=True)
        if not crash_rep["resume_passed"]:
            raise RuntimeError("Crash recovery test FAILED!")
        print("\nCRASH RECOVERY PASSED!", flush=True)
        return 0

    print("=== Step 1: Hardware & Software Environment ===", flush=True)
    hw = collect_hardware_env()
    (STAGE2_DIR / "configs" / "hardware_env.json").write_text(
        json.dumps(hw, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CPU: {hw['cpu_model']} ({hw['physical_cores']}C/{hw['logical_cores']}T), RAM: {hw['total_ram_gb']} GB ({hw['available_ram_gb']} GB avail)", flush=True)
    print("\n=== Step 2: Numerical Equivalence Verification ===", flush=True)
    equiv = verify_numerical_equivalence(df)
    print(json.dumps(equiv, indent=2), flush=True)

    fems_12 = [
        [[float(df.iloc[i][f"f{k}_dx_m"]), float(df.iloc[i][f"f{k}_dy_m"])] for k in range(1, 5)]
        for i in range(12)
    ]

    bench_rows: list[dict[str, Any]] = []
    print("\n=== Step 3: Parallel Scaling Benchmarks ===", flush=True)
    for w in [1, 2, 3, 4, 6]:
        b = run_pool_benchmark(fems_12, 0.100, w, "auto")
        bench_rows.append(b)
        print(f"h=0.100 w={w}: wall={b['wall_seconds']}s rate={b['throughput_configs_per_min']}/min rss={b['peak_worker_rss_mb']}MB ram={b['max_system_ram_pct']}%", flush=True)

    for w in [1, 2, 3, 4, 6]:
        b = run_pool_benchmark(fems_12[:6], 0.050, w, "auto")
        bench_rows.append(b)
        print(f"h=0.050 w={w}: wall={b['wall_seconds']}s rate={b['throughput_configs_per_min']}/min rss={b['peak_worker_rss_mb']}MB ram={b['max_system_ram_pct']}%", flush=True)

    for smode in ["direct_splu", "amg_cg"]:
        for w in ([1, 2] if smode == "direct_splu" else [1, 2, 3, 4]):
            b = run_pool_benchmark(fems_12[:4], 0.025, w, smode)
            bench_rows.append(b)
            print(f"h=0.025 ({smode}) w={w}: wall={b['wall_seconds']}s rate={b['throughput_configs_per_min']}/min rss={b['peak_worker_rss_mb']}MB ram={b['max_system_ram_pct']}%", flush=True)

    # Single-worker h=0.0125 mm with amg_cg
    b125 = run_pool_benchmark(fems_12[:1], 0.0125, 1, "amg_cg")
    bench_rows.append(b125)
    print(f"h=0.0125 (amg_cg) w=1: wall={b125['wall_seconds']}s nodes={b125['avg_nodes']} tris={b125['avg_tris']} rss={b125['peak_worker_rss_mb']}MB ram={b125['max_system_ram_pct']}%", flush=True)

    # Save benchmark CSV
    bench_csv = STAGE2_DIR / "tables" / "hardware_benchmark.csv"
    with bench_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bench_rows)

    # Select optimal sustainable workers (maximize throughput while max_system_ram_pct < 85%)
    def best_for(h_val: float, preferred_solver: str | None = None) -> dict[str, Any]:
        cands = [
            r for r in bench_rows
            if abs(r["h_mm"] - h_val) < 1e-9
            and (preferred_solver is None or r["solver_mode"] == preferred_solver)
            and r["max_system_ram_pct"] < 85.0
        ]
        if not cands:
            cands = [r for r in bench_rows if abs(r["h_mm"] - h_val) < 1e-9]
        best = max(cands, key=lambda r: r["throughput_configs_per_min"])
        return {"workers": best["workers"], "solver_mode": best["solver_mode"], "throughput_per_min": best["throughput_configs_per_min"], "peak_worker_rss_mb": best["peak_worker_rss_mb"]}

    optimal = {
        "0.1000": best_for(0.100),
        "0.0500": best_for(0.050),
        "0.0250": best_for(0.025),
        "0.0125": best_for(0.0125, "amg_cg"),
        "equivalence_checks": equiv,
    }
    (STAGE2_DIR / "configs" / "optimal_workers.json").write_text(
        json.dumps(optimal, indent=2) + "\n", encoding="utf-8"
    )
    print("\nOptimal parallel config:", json.dumps(optimal, indent=2), flush=True)

    print("\n=== Step 4: Pilot & Forced Crash-Recovery Test ===", flush=True)
    crash_rep = run_crash_recovery_pilot(df)
    (STAGE2_DIR / "logs" / "crash_recovery_test.json").write_text(
        json.dumps(crash_rep, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(crash_rep, indent=2), flush=True)
    if not crash_rep["resume_passed"]:
        raise RuntimeError("Crash recovery test FAILED!")
    print("\nALL BENCHMARKS & CRASH RECOVERY PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
