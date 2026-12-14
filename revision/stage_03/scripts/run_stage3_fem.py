"""Resumable parallel FEM observable campaign and frozen dataset exporter for Stage 3."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")

import argparse
import concurrent.futures
import json
import logging
import multiprocessing as mp
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from stage3_checkpoint import Stage3CheckpointDB  # noqa: E402
from stage3_common import (  # noqa: E402
    DATA_CSV,
    F_TARGET_COLS,
    STAGE3_DIR,
    W_TARGET_COLS,
    json_out,
    sha256_file,
    w_to_f,
)
from stage3_fem_worker import execute_task, init_worker  # noqa: E402


DEFAULT_DB_PATH = STAGE3_DIR / "checkpoints" / "stage03_fem.sqlite"
DEFAULT_PROGRESS_PATH = STAGE3_DIR / "progress.json"
DEFAULT_LOG_PATH = STAGE3_DIR / "logs" / "fem_campaign.log"
DEFAULT_SELECTED_CSV = STAGE3_DIR / "configs" / "selected_5000.csv"


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage03_fem")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def build_tasks_from_selection(
    selected_df: pd.DataFrame,
    *,
    experiment_id: str,
    protocol_version: str,
    mesh_mm: float,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for row in selected_df.to_dict(orient="records"):
        sid = int(row["sample_id"])
        fem_disp = [[float(row[f"f{k}_dx_m"]), float(row[f"f{k}_dy_m"])] for k in range(1, 5)]
        tasks.append(
            {
                "experiment_id": experiment_id,
                "config_id": sid,
                "protocol_version": protocol_version,
                "mesh_mm": float(mesh_mm),
                "drive_mode": "both_reused",
                "payload": {
                    "sample_id": sid,
                    "original_row_index": int(row["original_row_index"]),
                    "source_seed": int(row["source_seed"]),
                    "split": str(row["split"]),
                    "fem_displacements_m": fem_disp,
                    "electrode_boundary_mesh_size_mm": float(mesh_mm),
                    "outer_mesh_size_mm": 2.0,
                    "solver_mode": "direct_splu",
                },
            }
        )
    return tasks


def run_fem_tasks(
    *,
    db_path: Path,
    progress_path: Path,
    log_path: Path,
    experiment_id: str,
    protocol_version: str,
    mesh_mm: float,
    workers: int,
    resume: bool = True,
    retry_failed: bool = False,
    limit: int | None = None,
    progress_interval: int = 10,
) -> dict[str, Any]:
    logger = setup_logger(log_path)
    t_start = time.perf_counter()

    with Stage3CheckpointDB(db_path) as db:
        if resume:
            rec = db.recover_interrupted(experiment_id)
            if rec:
                logger.info(f"[{experiment_id}] Recovered {rec} interrupted 'running' tasks -> 'pending'.")
        if retry_failed:
            ret = db.retry_failed(experiment_id)
            if ret:
                logger.info(f"[{experiment_id}] Reset {ret} failed tasks -> 'pending'.")

        pending = db.fetch_pending(
            experiment_id, protocol_version=protocol_version, mesh_mm=mesh_mm, limit=limit
        )
        if not pending:
            logger.info(f"[{experiment_id}] No pending tasks remain.")
            return db.export_progress_json(
                progress_path, active_workers=0, active_experiment=experiment_id
            )

        logger.info(f"[{experiment_id}] Running {len(pending)} FEM tasks with workers={workers}, mesh={mesh_mm:.3f}mm.")
        db.export_progress_json(progress_path, active_workers=workers, active_experiment=experiment_id)

        interrupted = False

        def _sig_handler(signum: int, frame: Any) -> None:
            nonlocal interrupted
            interrupted = True
            logger.warning(f"Signal {signum} caught; draining active workers...")

        prev_int = signal.signal(signal.SIGINT, _sig_handler)
        ctx = mp.get_context("spawn")
        session_done = 0
        task_iter = iter(pending)
        max_in_flight = max(workers * 2, workers)
        in_flight: dict[concurrent.futures.Future, dict[str, Any]] = {}

        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=init_worker,
            ) as pool:
                while len(in_flight) < max_in_flight and not interrupted:
                    try:
                        t = next(task_iter)
                    except StopIteration:
                        break
                    db.mark_running(t["task_key"])
                    in_flight[pool.submit(execute_task, t)] = t

                while in_flight:
                    done, _ = concurrent.futures.wait(
                        in_flight.keys(), timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done:
                        t = in_flight.pop(fut)
                        tkey = t["task_key"]
                        try:
                            out = fut.result()
                        except Exception as exc:
                            db.save_failed(tkey, type(exc).__name__, f"Worker exception: {exc}", runtime_seconds=0.0)
                            logger.error(f"[{experiment_id}] Worker crash on {tkey}: {exc}")
                        else:
                            if out.get("ok"):
                                db.save_completed(tkey, out["result"], float(out["runtime_seconds"]))
                                session_done += 1
                            else:
                                st = db.save_failed(
                                    tkey,
                                    str(out.get("error_type", "WorkerError")),
                                    str(out.get("error_message", "Unknown")),
                                    runtime_seconds=float(out.get("runtime_seconds", 0.0)),
                                )
                                logger.warning(f"[{experiment_id}] Task {tkey} -> {st}: {out.get('error_message')}")

                        if session_done % progress_interval == 0 or not in_flight:
                            elapsed = time.perf_counter() - t_start
                            prog = db.export_progress_json(
                                progress_path,
                                active_workers=workers,
                                session_elapsed_s=elapsed,
                                session_completed_count=session_done,
                                active_experiment=experiment_id,
                            )
                            exp_info = prog["experiments"].get(experiment_id, {})
                            logger.info(
                                f"[{experiment_id}] {exp_info.get('completed', 0)}/{exp_info.get('total', 0)} "
                                f"({exp_info.get('completion_pct', 0)}%) | rate={prog['session_throughput_tasks_per_min']:.1f}/min | "
                                f"ETA={prog['estimated_remaining_seconds']}s | RAM={prog['ram_used_gb']}/{prog['ram_total_gb']}GB"
                            )

                        if not interrupted:
                            try:
                                nxt = next(task_iter)
                            except StopIteration:
                                pass
                            else:
                                db.mark_running(nxt["task_key"])
                                in_flight[pool.submit(execute_task, nxt)] = nxt
        finally:
            signal.signal(signal.SIGINT, prev_int)

        if not interrupted:
            retries = db.fetch_pending(experiment_id, protocol_version=protocol_version, mesh_mm=mesh_mm)
            if retries:
                logger.info(f"[{experiment_id}] Retrying {len(retries)} pending_retry tasks serially...")
                init_worker()
                for t in retries:
                    db.mark_running(t["task_key"], worker_pid=os.getpid())
                    out = execute_task(t)
                    if out.get("ok"):
                        db.save_completed(t["task_key"], out["result"], float(out["runtime_seconds"]))
                        session_done += 1
                    else:
                        db.save_failed(
                            t["task_key"],
                            str(out.get("error_type", "WorkerError")),
                            str(out.get("error_message", "Unknown")),
                            runtime_seconds=float(out.get("runtime_seconds", 0.0)),
                        )

        elapsed = time.perf_counter() - t_start
        return db.export_progress_json(
            progress_path,
            active_workers=0,
            session_elapsed_s=elapsed,
            session_completed_count=session_done,
            active_experiment=experiment_id,
        )


def export_dataset(
    *,
    db_path: Path,
    selected_csv: Path,
    experiment_id: str,
    protocol_version: str,
    out_dir: Path,
) -> Path:
    sel_df = pd.read_csv(selected_csv)
    sel_meta = json.loads((STAGE3_DIR / "configs" / "selection_meta.json").read_text(encoding="utf-8"))
    with Stage3CheckpointDB(db_path) as db:
        rows_db = db.conn.execute(
            "SELECT * FROM tasks WHERE experiment_id = ? AND protocol_version = ? ORDER BY rowid ASC;",
            (experiment_id, protocol_version),
        ).fetchall()

    by_sid = {int(r["config_id"]): dict(r) for r in rows_db}
    export_rows: list[dict[str, Any]] = []
    for src in sel_df.to_dict(orient="records"):
        sid = int(src["sample_id"])
        rec_db = by_sid.get(sid)
        row: dict[str, Any] = {
            "sample_id": sid,
            "original_row_index": int(src["original_row_index"]),
            "source_seed": int(src["source_seed"]),
            "split": str(src["split"]),
        }
        for c in W_TARGET_COLS:
            row[c] = float(src[c])
        for c in F_TARGET_COLS:
            row[c] = float(src[c])
        for k in range(1, 4):
            row[f"hist_min{k}_x_m"] = float(src[f"hist_min{k}_x_m"])
            row[f"hist_min{k}_y_m"] = float(src[f"hist_min{k}_y_m"])
        row["hist_min_pairwise_distance_m"] = float(src["hist_min_pairwise_distance_m"])

        if rec_db is None or rec_db["state"] != "completed" or rec_db["result_json"] is None:
            row.update(
                {
                    "task_state": rec_db["state"] if rec_db else "missing",
                    "solver_status": rec_db["solver_status"] if rec_db else "missing",
                    "in_phase_status": "missing",
                    "opp_phase_status": "missing",
                    "valid_in_phase": False,
                    "valid_opp_phase": False,
                    "valid_in_hessians": False,
                    "valid_opp_hessians": False,
                    "valid_all_features": False,
                }
            )
            export_rows.append(row)
            continue

        res = json.loads(rec_db["result_json"])
        in_ph = res.get("in_phase", {})
        opp = res.get("opposite_phase", {})

        in_status = str(in_ph.get("status", res.get("in_phase_status", "missing")))
        opp_status = str(opp.get("status", res.get("opp_phase_status", "missing")))
        in_mins = in_ph.get("minima_m", [])
        opp_mins = opp.get("minima_m", [])
        valid_in = in_status == "accepted" and len(in_mins) == 3
        valid_opp = opp_status == "accepted" and len(opp_mins) == 1
        valid_in_h = bool(in_ph.get("valid_hessians", False)) and valid_in
        valid_opp_h = bool(opp.get("valid_hessian", False)) and valid_opp

        row.update(
            {
                "task_state": "completed",
                "mesh_central_mm": float(rec_db["mesh_mm"]),
                "mesh_electrode_mm": float(rec_db["mesh_mm"]),
                "mesh_outer_mm": 2.0,
                "protocol_version": str(protocol_version),
                "solver_method": str(res.get("solver_method", "direct_splu")),
                "solver_status": str(res.get("solver_status", "unknown")),
                "node_count": int(res.get("node_count", 0)),
                "triangle_count": int(res.get("triangle_count", 0)),
                "in_phase_status": in_status,
                "in_phase_rejection_reason": str(in_ph.get("rejection_reason", "")),
                "in_phase_rel_res": float(in_ph.get("relative_free_residual", np.nan)),
                "in_min_pairwise_distance_m": float(in_ph["min_pairwise_distance_m"]) if in_ph.get("min_pairwise_distance_m") is not None else np.nan,
                "in_rejected_candidate_count": int(in_ph.get("rejected_candidate_count", -1)),
                "in_selected_interp_sensitive_count": int(in_ph.get("selected_interpolation_sensitive_count", -1)),
                "opp_phase_status": opp_status,
                "opp_phase_rejection_reason": str(opp.get("rejection_reason", "")),
                "opp_phase_rel_res": float(opp.get("relative_free_residual", np.nan)),
                "opp_rejected_candidate_count": int(opp.get("rejected_candidate_count", -1)),
                "valid_in_phase": bool(valid_in),
                "valid_opp_phase": bool(valid_opp),
                "valid_in_hessians": bool(valid_in_h),
                "valid_opp_hessians": bool(valid_opp_h),
                "valid_all_features": bool(valid_in and valid_opp and valid_in_h and valid_opp_h),
                "t_mesh_s": float(res.get("t_mesh_s", np.nan)),
                "t_assemble_s": float(res.get("t_assemble_s", np.nan)),
                "t_factor_s": float(res.get("t_factor_s", np.nan)),
                "t_in_solve_s": float(res.get("t_in_solve_s", np.nan)),
                "t_in_minima_s": float(res.get("t_in_minima_s", np.nan)),
                "t_opp_solve_s": float(res.get("t_opp_solve_s", np.nan)),
                "t_opp_minima_s": float(res.get("t_opp_minima_s", np.nan)),
                "t_total_s": float(res.get("t_total_s", np.nan)),
                "peak_rss_mb": float(res.get("peak_rss_mb", np.nan)),
            }
        )

        in_psis = in_ph.get("psi_values", [])
        in_eigs = in_ph.get("hessian_eigenvalues", [])
        in_hmats = in_ph.get("hessian_triples", [])
        for k in range(1, 4):
            idx = k - 1
            row[f"in_min{k}_x_m"] = float(in_mins[idx][0]) if idx < len(in_mins) else np.nan
            row[f"in_min{k}_y_m"] = float(in_mins[idx][1]) if idx < len(in_mins) else np.nan
            row[f"in_min{k}_psi"] = float(in_psis[idx]) if idx < len(in_psis) else np.nan
            ev = in_eigs[idx] if idx < len(in_eigs) and in_eigs[idx] is not None else [np.nan, np.nan]
            row[f"in_min{k}_eig1"] = float(ev[0])
            row[f"in_min{k}_eig2"] = float(ev[1])
            hm = in_hmats[idx] if idx < len(in_hmats) and in_hmats[idx] is not None else [np.nan, np.nan, np.nan]
            row[f"in_min{k}_hess_xx"] = float(hm[0])
            row[f"in_min{k}_hess_xy"] = float(hm[1])
            row[f"in_min{k}_hess_yy"] = float(hm[2])

        row["opp_min_x_m"] = float(opp_mins[0][0]) if len(opp_mins) == 1 else np.nan
        row["opp_min_y_m"] = float(opp_mins[0][1]) if len(opp_mins) == 1 else np.nan
        row["opp_min_psi"] = float(opp.get("psi_value")) if opp.get("psi_value") is not None else np.nan
        o_ev = opp.get("hessian_eigenvalues") or [np.nan, np.nan]
        row["opp_min_eig1"] = float(o_ev[0])
        row["opp_min_eig2"] = float(o_ev[1])
        o_hm = opp.get("hessian_triple") or [np.nan, np.nan, np.nan]
        row["opp_min_hess_xx"] = float(o_hm[0])
        row["opp_min_hess_xy"] = float(o_hm[1])
        row["opp_min_hess_yy"] = float(o_hm[2])
        export_rows.append(row)

    out_df = pd.DataFrame(export_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "extended_observables_5000.parquet"
    csv_path = out_dir / "extended_observables_5000.csv"
    out_df.to_parquet(parquet_path, index=False)
    out_df.to_csv(csv_path, index=False)

    # Assertions on frozen dataset
    tr_ids = set(out_df.loc[out_df["split"] == "train", "sample_id"].tolist())
    te_ids = set(out_df.loc[out_df["split"] == "test", "sample_id"].tolist())
    assert len(tr_ids & te_ids) == 0, "Train/test overlap detected in exported dataset!"
    assert out_df["sample_id"].is_unique, "Duplicate sample_ids in exported dataset!"

    # Summary & Manifest
    summary = {
        "n_total": int(len(out_df)),
        "n_train": int((out_df["split"] == "train").sum()),
        "n_test": int((out_df["split"] == "test").sum()),
        "n_completed": int((out_df["task_state"] == "completed").sum()),
        "n_valid_in_phase": int(out_df["valid_in_phase"].sum()),
        "n_valid_opp_phase": int(out_df["valid_opp_phase"].sum()),
        "n_valid_in_hessians": int(out_df["valid_in_hessians"].sum()),
        "n_valid_opp_hessians": int(out_df["valid_opp_hessians"].sum()),
        "n_valid_all_features": int(out_df["valid_all_features"].sum()),
        "n_valid_all_train": int(((out_df["split"] == "train") & out_df["valid_all_features"]).sum()),
        "n_valid_all_test": int(((out_df["split"] == "test") & out_df["valid_all_features"]).sum()),
        "in_phase_status_counts": {str(k): int(v) for k, v in out_df["in_phase_status"].value_counts().items()},
        "opp_phase_status_counts": {str(k): int(v) for k, v in out_df["opp_phase_status"].value_counts().items()},
        "mean_t_total_s": float(out_df["t_total_s"].mean()),
        "mean_t_opp_solve_s": float(out_df["t_opp_solve_s"].mean()),
        "max_peak_rss_mb": float(out_df["peak_rss_mb"].max()),
        "mean_node_count": float(out_df["node_count"].mean()),
        "mean_triangle_count": float(out_df["triangle_count"].mean()),
    }
    json_out(STAGE3_DIR / "results" / "fem_observables" / "fem_summary.json", summary)

    manifest = {
        "dataset_parquet": str(parquet_path.relative_to(STAGE3_DIR.parent.parent).as_posix()),
        "dataset_parquet_sha256": sha256_file(parquet_path),
        "dataset_csv": str(csv_path.relative_to(STAGE3_DIR.parent.parent).as_posix()),
        "dataset_csv_sha256": sha256_file(csv_path),
        "source_csv": sel_meta["source_csv"],
        "source_csv_sha256": sel_meta["source_csv_sha256"],
        "source_commit_sha": sel_meta["git_head_sha"],
        "selection_seed": sel_meta["selection_seed"],
        "split_protocol": sel_meta["split_protocol"],
        "numerical_protocol": {
            "protocol_version": protocol_version,
            "mesh_central_mm": 0.100,
            "mesh_electrode_mm": 0.100,
            "mesh_outer_mm": 2.0,
            "mesh_size_min_mm": 0.100,
            "mesh_size_max_mm": 1.0,
            "solver_method": "direct_splu_with_opposite_phase_reuse",
            "in_phase_potentials_v": [1.0, 1.0, 1.0, 1.0],
            "opposite_phase_potentials_v": [1.0, -1.0, -1.0, 1.0],
            "minima_mode": "robust",
            "polar_sort_applied_to_hessians": True,
        },
        "units": {
            "displacements_and_coordinates": "metres (m)",
            "pseudopotential_psi": "V^2 / m^2",
            "hessian_entries_and_eigenvalues": "V^2 / m^4",
            "time": "seconds (s)",
            "memory": "MiB",
        },
        "counts": summary,
    }
    json_out(out_dir / "dataset_manifest.json", manifest)
    print(f"Exported frozen dataset ({len(out_df)} rows, valid_all={summary['n_valid_all_features']}) -> {parquet_path}")
    return parquet_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 parallel FEM observable generator.")
    parser.add_argument("--experiment-id", default="stage3_fem_5000")
    parser.add_argument("--protocol-version", default="stage3_v1")
    parser.add_argument("--mesh-mm", type=float, default=0.100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--selected-csv", type=Path, default=DEFAULT_SELECTED_CSV)
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args(argv)

    if args.status:
        with Stage3CheckpointDB(args.db) as db:
            print(json.dumps(db.export_progress_json(args.progress), indent=2))
        return 0

    if not args.export_only:
        sel_df = pd.read_csv(args.selected_csv)
        tasks = build_tasks_from_selection(
            sel_df,
            experiment_id=args.experiment_id,
            protocol_version=args.protocol_version,
            mesh_mm=args.mesh_mm,
        )
        with Stage3CheckpointDB(args.db) as db:
            db.register_tasks(tasks)
        prog = run_fem_tasks(
            db_path=args.db,
            progress_path=args.progress,
            log_path=args.log,
            experiment_id=args.experiment_id,
            protocol_version=args.protocol_version,
            mesh_mm=args.mesh_mm,
            workers=args.workers,
            resume=True,
            retry_failed=args.retry_failed,
        )
        exp_info = prog["experiments"].get(args.experiment_id, {})
        if exp_info.get("completed", 0) == exp_info.get("total", 0) and exp_info.get("total", 0) > 0:
            export_dataset(
                db_path=args.db,
                selected_csv=args.selected_csv,
                experiment_id=args.experiment_id,
                protocol_version=args.protocol_version,
                out_dir=STAGE3_DIR / "datasets",
            )
    else:
        export_dataset(
            db_path=args.db,
            selected_csv=args.selected_csv,
            experiment_id=args.experiment_id,
            protocol_version=args.protocol_version,
            out_dir=STAGE3_DIR / "datasets",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
