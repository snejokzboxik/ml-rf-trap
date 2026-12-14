"""Stage 3 FEM pilot, Hessian polar-alignment check, worker benchmark, curvature stability, and crash-recovery test."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import json
import multiprocessing as mp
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

STAGE2_SCRIPTS = Path(__file__).resolve().parents[2] / "stage_02" / "scripts"
if str(STAGE2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE2_SCRIPTS))

from fem_core import (  # noqa: E402
    FastRecoveredField,
    _fast_finite_difference_hessian,
    build_stage2_forward_config,
    generate_stage2_mesh,
    prepare_reusable_system,
)
from fem_observables import evaluate_stage3_observables  # noqa: E402
from rf_trap_forward.field import recover_nodal_electric_field  # noqa: E402
from rf_trap_forward.geometry import build_geometry_from_absolute_displacements  # noqa: E402
from stage3_checkpoint import Stage3CheckpointDB  # noqa: E402
from stage3_common import STAGE3_DIR, W_TARGET_COLS, json_out, w_to_f  # noqa: E402
from stage3_fem_worker import execute_task, init_worker  # noqa: E402
from run_stage3_fem import build_tasks_from_selection, run_fem_tasks  # noqa: E402


def _extract_fem(row: pd.Series) -> list[list[float]]:
    return [[float(row[f"f{k}_dx_m"]), float(row[f"f{k}_dy_m"])] for k in range(1, 5)]


def run_pilot_checks() -> dict[str, Any]:
    s2_csv = Path(__file__).resolve().parents[2] / "stage_02" / "results" / "additional_observables" / "additional_observables_200.csv"
    s2_df = pd.read_csv(s2_csv).iloc[:12].copy()
    sel_df = pd.read_csv(STAGE3_DIR / "configs" / "selected_5000.csv").iloc[:12].copy()

    # 1. Exact agreement vs Stage 2 (12 rows) + W-to-F check + polar-sorted Hessian verification
    max_in_diff_um = 0.0
    max_opp_diff_um = 0.0
    max_opp_eig_rel = 0.0
    max_hess_polar_rel = 0.0
    max_wf_diff = 0.0

    serial_res: dict[int, dict[str, Any]] = {}
    for _, r in s2_df.iterrows():
        sid = int(r["sample_id"])
        w_vec = np.asarray([float(r[c]) for c in W_TARGET_COLS], dtype=float)
        f_mat = np.asarray(_extract_fem(r), dtype=float)
        max_wf_diff = max(max_wf_diff, float(np.max(np.abs(w_to_f(w_vec) - f_mat.ravel()))))

        out = evaluate_stage3_observables(f_mat, central_mesh_size_mm=0.10, solver_mode="direct_splu", keep_gmsh_alive=True)
        serial_res[sid] = out
        in_mins = np.asarray(out["in_phase"]["minima_m"], dtype=float)
        s2_in = np.asarray([[r[f"in_min{k}_x_m"], r[f"in_min{k}_y_m"]] for k in range(1, 4)], dtype=float)
        max_in_diff_um = max(max_in_diff_um, float(np.max(np.linalg.norm(in_mins - s2_in, axis=1)) * 1e6))

        opp_min = np.asarray(out["opposite_phase"]["minima_m"][0], dtype=float)
        s2_opp = np.asarray([r["opp_min_x_m"], r["opp_min_y_m"]], dtype=float)
        max_opp_diff_um = max(max_opp_diff_um, float(np.linalg.norm(opp_min - s2_opp) * 1e6))

        ev_opp = np.asarray(out["opposite_phase"]["hessian_eigenvalues"], dtype=float)
        s2_ev_opp = np.asarray([r["opp_min_eig1"], r["opp_min_eig2"]], dtype=float)
        max_opp_eig_rel = max(max_opp_eig_rel, float(np.max(np.abs(ev_opp - s2_ev_opp) / s2_ev_opp)))

        # Independently verify in-phase Hessian eigenvalues correspond strictly to sorted in_min{k} coordinates!
        cfg = build_stage2_forward_config(0.10, electrode_boundary_mesh_size_mm=0.10, outer_mesh_size_mm=2.0)
        geom = build_geometry_from_absolute_displacements(cfg.geometry, f_mat)
        tm = generate_stage2_mesh(geom, cfg.mesh, keep_gmsh_alive=True)
        sys_lin = prepare_reusable_system(tm, solver_mode="direct_splu")
        pot, _, _, _ = sys_lin.solve_for_potentials(cfg.geometry.resolved_electrode_potentials_v, cfg.geometry.outer_potential_v, cfg.solver)
        rec = FastRecoveredField(geom, tm.mesh, recover_nodal_electric_field(tm.mesh, pot))
        for k in range(3):
            hm = _fast_finite_difference_hessian(rec, in_mins[k], cfg.minima.hessian_step_m)
            ev_ind = np.sort(np.linalg.eigvalsh(hm))
            ev_rep = np.asarray(out["in_phase"]["hessian_eigenvalues"][k], dtype=float)
            max_hess_polar_rel = max(max_hess_polar_rel, float(np.max(np.abs(ev_ind - ev_rep) / np.maximum(np.abs(ev_ind), 1e-12))))

    # 2. Worker benchmark: workers=4 vs workers=6 on 12 configs + serial vs parallel consistency
    tasks_12 = build_tasks_from_selection(s2_df.assign(
        original_row_index=np.arange(12),
        source_seed=0,
        split="pilot",
    ), experiment_id="pilot_bench", protocol_version="stage3_v1", mesh_mm=0.10)
    for t in tasks_12:
        t["task_key"] = f"pilot_bench|{t['config_id']}"

    bench_rows = []
    ctx = mp.get_context("spawn")
    par_results: dict[int, dict[str, Any]] = {}
    for nw in (4, 6):
        t0 = time.perf_counter()
        peak_sys_pct = 0.0
        peak_worker_rss = 0.0
        with concurrent.futures.ProcessPoolExecutor(max_workers=nw, mp_context=ctx, initializer=init_worker) as pool:
            fut_to_sid = {pool.submit(execute_task, t): int(t["config_id"]) for t in tasks_12}
            for f in concurrent.futures.as_completed(fut_to_sid):
                peak_sys_pct = max(peak_sys_pct, psutil.virtual_memory().percent)
                r = f.result()
                assert r["ok"], f"Pilot task failed: {r}"
                peak_worker_rss = max(peak_worker_rss, float(r["result"].get("peak_rss_mb", 0.0)))
                if nw == 6:
                    par_results[fut_to_sid[f]] = r["result"]
        wall = time.perf_counter() - t0
        bench_rows.append(
            {
                "workers": nw,
                "n_configs": 12,
                "wall_seconds": round(wall, 3),
                "throughput_configs_per_min": round(12.0 / wall * 60.0, 2),
                "peak_worker_rss_mb": round(peak_worker_rss, 1),
                "peak_system_ram_pct": round(peak_sys_pct, 1),
            }
        )

    max_ser_par_um = 0.0
    for sid, r_ser in serial_res.items():
        r_par = par_results[sid]
        d_in = np.max(np.linalg.norm(np.asarray(r_ser["in_phase"]["minima_m"]) - np.asarray(r_par["in_phase"]["minima_m"]), axis=1) * 1e6)
        d_opp = np.linalg.norm(np.asarray(r_ser["opposite_phase"]["minima_m"][0]) - np.asarray(r_par["opposite_phase"]["minima_m"][0])) * 1e6
        max_ser_par_um = max(max_ser_par_um, float(d_in), float(d_opp))

    # 3. Curvature mesh-stability check on 20 pilot configs (h=0.100 mm vs h=0.050 mm) in parallel
    curv_df = pd.concat([s2_df.iloc[:10], sel_df.iloc[:10]], ignore_index=True).assign(
        original_row_index=np.arange(20), source_seed=0, split="curv"
    )
    t_c100 = build_tasks_from_selection(curv_df, experiment_id="curv100", protocol_version="stage3_v1", mesh_mm=0.10)
    t_c050 = build_tasks_from_selection(curv_df, experiment_id="curv050", protocol_version="stage3_v1", mesh_mm=0.05)
    for t in t_c100 + t_c050:
        t["task_key"] = f"{t['experiment_id']}|{t['config_id']}"
    res100_map: dict[int, dict[str, Any]] = {}
    res050_map: dict[int, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6, mp_context=ctx, initializer=init_worker) as pool:
        f100 = {pool.submit(execute_task, t): int(t["config_id"]) for t in t_c100}
        for f in concurrent.futures.as_completed(f100):
            res100_map[f100[f]] = f.result()["result"]
        f050 = {pool.submit(execute_task, t): int(t["config_id"]) for t in t_c050}
        for f in concurrent.futures.as_completed(f050):
            res050_map[f050[f]] = f.result()["result"]

    opp_rel_diffs = []
    in_rel_diffs = []
    in_neg_count = 0
    opp_neg_count = 0
    for sid in curv_df["sample_id"].astype(int).tolist():
        r100 = res100_map[sid]
        r050 = res050_map[sid]
        e_o100 = np.asarray(r100["opposite_phase"]["hessian_eigenvalues"], dtype=float)
        e_o050 = np.asarray(r050["opposite_phase"]["hessian_eigenvalues"], dtype=float)
        if np.any(e_o100 <= 0) or np.any(e_o050 <= 0):
            opp_neg_count += 1
        opp_rel_diffs.extend((np.abs(e_o100 - e_o050) / np.abs(e_o050)).tolist())

        e_i100 = np.asarray(r100["in_phase"]["hessian_eigenvalues"], dtype=float)
        e_i050 = np.asarray(r050["in_phase"]["hessian_eigenvalues"], dtype=float)
        if np.any(e_i100 <= 0) or np.any(e_i050 <= 0):
            in_neg_count += 1
        in_rel_diffs.extend((np.abs(e_i100 - e_i050) / np.maximum(np.abs(e_i050), 1e-12)).ravel().tolist())

    summary = {
        "n_stage2_overlap_checked": int(len(s2_df)),
        "max_in_phase_diff_vs_stage2_um": max_in_diff_um,
        "max_opp_phase_diff_vs_stage2_um": max_opp_diff_um,
        "max_opp_eig_rel_diff_vs_stage2": max_opp_eig_rel,
        "max_polar_aligned_hessian_rel_error": max_hess_polar_rel,
        "max_w_to_f_diff": max_wf_diff,
        "max_serial_vs_parallel_diff_um": max_ser_par_um,
        "worker_benchmark": bench_rows,
        "curvature_stability_20cfg_h100_vs_h050": {
            "n_configs": 20,
            "opp_neg_or_zero_count": opp_neg_count,
            "opp_eig_rel_diff_median": float(np.median(opp_rel_diffs)),
            "opp_eig_rel_diff_p95": float(np.quantile(opp_rel_diffs, 0.95)),
            "opp_eig_rel_diff_max": float(np.max(opp_rel_diffs)),
            "in_neg_or_zero_count": in_neg_count,
            "in_eig_rel_diff_median": float(np.median(in_rel_diffs)),
            "in_eig_rel_diff_p95": float(np.quantile(in_rel_diffs, 0.95)),
            "in_eig_rel_diff_max": float(np.max(in_rel_diffs)),
        },
    }
    json_out(STAGE3_DIR / "logs" / "pilot_validation.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def run_crash_recovery_test() -> dict[str, Any]:
    db_path = STAGE3_DIR / "checkpoints" / "pilot_crash_test.sqlite"
    prog_path = STAGE3_DIR / "logs" / "pilot_crash_progress.json"
    log_path = STAGE3_DIR / "logs" / "pilot_crash.log"
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()

    sel_df = pd.read_csv(STAGE3_DIR / "configs" / "selected_5000.csv").iloc[:12].copy()
    exp_id = "pilot_crash_12"
    tasks = build_tasks_from_selection(sel_df, experiment_id=exp_id, protocol_version="stage3_v1", mesh_mm=0.10)
    with Stage3CheckpointDB(db_path) as db:
        inserted = db.register_tasks(tasks)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--crash-child",
        "--db", str(db_path),
        "--progress", str(prog_path),
        "--log", str(log_path),
    ]
    proc = subprocess.Popen(cmd, cwd=STAGE3_DIR.parent.parent)
    t_wait = time.perf_counter()
    killed = False
    while time.perf_counter() - t_wait < 90.0:
        time.sleep(0.5)
        if prog_path.exists():
            try:
                st = json.loads(prog_path.read_text(encoding="utf-8"))
                comp = st["experiments"].get(exp_id, {}).get("completed", 0)
                if comp >= 5:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
                    killed = True
                    break
            except Exception:
                pass
    proc.wait(timeout=10)
    assert killed, "Failed to interrupt child process during crash test!"

    with Stage3CheckpointDB(db_path) as db:
        pre_resume = db.summary(exp_id)
        dup_inserted = db.register_tasks(tasks)

    # Resume to completion
    run_fem_tasks(
        db_path=db_path,
        progress_path=prog_path,
        log_path=log_path,
        experiment_id=exp_id,
        protocol_version="stage3_v1",
        mesh_mm=0.10,
        workers=3,
        resume=True,
    )

    with Stage3CheckpointDB(db_path) as db:
        post_resume = db.summary(exp_id)
        rows = db.get_completed_results(exp_id, protocol_version="stage3_v1")

    # Compare 1 resumed config against fresh serial execution
    r0 = rows[0]
    sid0 = int(r0["config_id"])
    src0 = sel_df.loc[sel_df["sample_id"] == sid0].iloc[0]
    fresh0 = evaluate_stage3_observables(_extract_fem(src0), central_mesh_size_mm=0.10, keep_gmsh_alive=False)
    diff_um = float(np.max(np.linalg.norm(np.asarray(r0["result"]["in_phase"]["minima_m"]) - np.asarray(fresh0["in_phase"]["minima_m"]), axis=1) * 1e6))

    crash_report = {
        "inserted_initial": inserted,
        "pre_resume_summary": pre_resume,
        "duplicate_register_inserted": dup_inserted,
        "post_resume_summary": post_resume,
        "unique_completed_configs": len({int(x["config_id"]) for x in rows}),
        "resumed_vs_fresh_max_diff_um": diff_um,
        "resume_passed": bool(
            pre_resume["completed"] >= 5
            and dup_inserted == 0
            and post_resume["completed"] == 12
            and post_resume["failed"] == 0
            and len({int(x["config_id"]) for x in rows}) == 12
            and diff_um == 0.0
        ),
    }
    json_out(STAGE3_DIR / "logs" / "crash_recovery_test.json", crash_report)
    print(json.dumps(crash_report, indent=2))
    return crash_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crash-child", action="store_true")
    parser.add_argument("--db", type=Path)
    parser.add_argument("--progress", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args(argv)

    if args.crash_child:
        run_fem_tasks(
            db_path=args.db,
            progress_path=args.progress,
            log_path=args.log,
            experiment_id="pilot_crash_12",
            protocol_version="stage3_v1",
            mesh_mm=0.10,
            workers=3,
            resume=False,
            progress_interval=1,
        )
        return 0

    pilot = run_pilot_checks()
    crash = run_crash_recovery_test()
    if not crash["resume_passed"]:
        raise RuntimeError("Crash recovery test failed!")
    if pilot["max_in_phase_diff_vs_stage2_um"] > 1e-6 or pilot["max_opp_phase_diff_vs_stage2_um"] > 1e-6:
        raise RuntimeError("Stage 2 numerical mismatch exceeds tolerance!")
    if pilot["max_polar_aligned_hessian_rel_error"] > 1e-10:
        raise RuntimeError("Polar-aligned Hessian mismatch exceeds tolerance!")
    print("ALL STAGE 3 PILOT & CRASH-RECOVERY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
