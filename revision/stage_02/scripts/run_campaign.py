"""Standalone resumable parallel FEM campaign runner with SQLite checkpointing."""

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

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from checkpoint_db import CheckpointDB  # noqa: E402
from worker import execute_task, init_worker  # noqa: E402


DEFAULT_STAGE2_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = DEFAULT_STAGE2_DIR / "checkpoints" / "stage02.sqlite"
DEFAULT_PROGRESS_PATH = DEFAULT_STAGE2_DIR / "progress.json"
DEFAULT_LOG_PATH = DEFAULT_STAGE2_DIR / "logs" / "campaign.log"


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage02_campaign")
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


def run_experiment_tasks(
    *,
    db_path: Path,
    progress_path: Path,
    log_path: Path,
    experiment_id: str,
    workers: int,
    mesh_mm: float | None = None,
    resume: bool = True,
    retry_failed: bool = False,
    limit: int | None = None,
    progress_interval_tasks: int = 5,
) -> dict[str, Any]:
    """Execute pending tasks for one experiment using a persistent spawn ProcessPool."""
    logger = setup_logger(log_path)
    t_session_start = time.perf_counter()

    with CheckpointDB(db_path) as db:
        if resume:
            recovered = db.recover_interrupted(experiment_id)
            if recovered:
                logger.info(f"[{experiment_id}] Recovered {recovered} interrupted ('running') tasks -> 'pending'.")
        if retry_failed:
            retried = db.retry_failed(experiment_id)
            if retried:
                logger.info(f"[{experiment_id}] Reset {retried} failed tasks -> 'pending'.")

        pending = db.fetch_pending(experiment_id, mesh_mm=mesh_mm, limit=limit)
        if not pending:
            logger.info(f"[{experiment_id}] No pending tasks (mesh_mm={mesh_mm}).")
            prog = db.export_progress_json(
                progress_path,
                active_workers=0,
                session_elapsed_s=0.0,
                session_completed_count=0,
                active_experiment=experiment_id,
            )
            return prog

        logger.info(
            f"[{experiment_id}] Starting {len(pending)} tasks with workers={workers}, mesh_mm={mesh_mm}."
        )
        db.export_progress_json(
            progress_path,
            active_workers=workers,
            session_elapsed_s=0.0,
            session_completed_count=0,
            active_experiment=experiment_id,
        )

        interrupted = False

        def _handle_sig(signum: int, frame: Any) -> None:
            nonlocal interrupted
            interrupted = True
            logger.warning(f"Signal {signum} received; draining in-flight tasks cleanly...")

        prev_int = signal.signal(signal.SIGINT, _handle_sig)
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
                # Prime the bounded queue
                while len(in_flight) < max_in_flight and not interrupted:
                    try:
                        t = next(task_iter)
                    except StopIteration:
                        break
                    db.mark_running(t["task_key"])
                    fut = pool.submit(execute_task, t)
                    in_flight[fut] = t

                while in_flight:
                    done, _ = concurrent.futures.wait(
                        in_flight.keys(),
                        timeout=1.0,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done:
                        t = in_flight.pop(fut)
                        tkey = t["task_key"]
                        try:
                            out = fut.result()
                        except Exception as exc:
                            db.save_failed(
                                tkey,
                                type(exc).__name__,
                                f"Worker crashed: {exc}",
                                runtime_seconds=0.0,
                            )
                            logger.error(f"[{experiment_id}] Worker exception on {tkey}: {exc}")
                        else:
                            if out.get("ok"):
                                res = out["result"]
                                # Note: geometry_overlap / solver_failed inside evaluate_fem_configuration
                                # are valid scientific outcomes and recorded as completed evaluations,
                                # unless an unexpected uncaught worker exception occurred.
                                db.save_completed(tkey, res, float(out["runtime_seconds"]))
                                session_done += 1
                            else:
                                st = db.save_failed(
                                    tkey,
                                    str(out.get("error_type", "WorkerError")),
                                    str(out.get("error_message", "Unknown")),
                                    runtime_seconds=float(out.get("runtime_seconds", 0.0)),
                                )
                                logger.warning(f"[{experiment_id}] Task {tkey} -> {st}: {out.get('error_message')}")

                        if session_done % progress_interval_tasks == 0 or not in_flight:
                            elapsed = time.perf_counter() - t_session_start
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
                                f"({exp_info.get('completion_pct', 0)}%) | "
                                f"rate={prog['session_throughput_tasks_per_min']:.1f}/min | "
                                f"ETA={prog['estimated_remaining_seconds']}s | "
                                f"RAM={prog['ram_used_gb']}/{prog['ram_total_gb']}GB"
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

        # Retry any pending_retry tasks automatically once after main pass if not interrupted
        if not interrupted:
            retry_tasks = db.fetch_pending(experiment_id, mesh_mm=mesh_mm)
            if retry_tasks:
                logger.info(f"[{experiment_id}] Retrying {len(retry_tasks)} pending_retry tasks...")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(workers, len(retry_tasks)),
                    mp_context=ctx,
                    initializer=init_worker,
                ) as pool:
                    fmap = {}
                    for t in retry_tasks:
                        db.mark_running(t["task_key"])
                        fmap[pool.submit(execute_task, t)] = t
                    for fut in concurrent.futures.as_completed(fmap):
                        t = fmap[fut]
                        tkey = t["task_key"]
                        try:
                            out = fut.result()
                            if out.get("ok"):
                                db.save_completed(tkey, out["result"], float(out["runtime_seconds"]))
                                session_done += 1
                            else:
                                db.save_failed(
                                    tkey,
                                    str(out.get("error_type", "WorkerError")),
                                    str(out.get("error_message", "Unknown")),
                                    runtime_seconds=float(out.get("runtime_seconds", 0.0)),
                                    permanent=True,
                                )
                        except Exception as exc:
                            db.save_failed(tkey, type(exc).__name__, str(exc), permanent=True)

        elapsed = time.perf_counter() - t_session_start
        prog = db.export_progress_json(
            progress_path,
            active_workers=0,
            session_elapsed_s=elapsed,
            session_completed_count=session_done,
            active_experiment=experiment_id,
        )
        logger.info(
            f"[{experiment_id}] Session finished: done={session_done} in {elapsed:.1f}s "
            f"(interrupted={interrupted})."
        )
        return prog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Resumable FEM Campaign Runner")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--progress-json", type=Path, default=DEFAULT_PROGRESS_PATH)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--experiment", type=str, default="all")
    parser.add_argument("--mesh-mm", type=float, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    if args.status:
        with CheckpointDB(args.db) as db:
            prog = db.export_progress_json(args.progress_json)
            print(json.dumps(prog, indent=2))
        return 0

    if args.experiment == "all":
        with CheckpointDB(args.db) as db:
            summary = db.get_summary_by_experiment()
            exps = list(summary.keys())
        for exp in exps:
            run_experiment_tasks(
                db_path=args.db,
                progress_path=args.progress_json,
                log_path=args.log_file,
                experiment_id=exp,
                workers=args.workers,
                mesh_mm=args.mesh_mm,
                resume=not args.no_resume,
                retry_failed=args.retry_failed,
                limit=args.limit,
            )
    else:
        run_experiment_tasks(
            db_path=args.db,
            progress_path=args.progress_json,
            log_path=args.log_file,
            experiment_id=args.experiment,
            workers=args.workers,
            mesh_mm=args.mesh_mm,
            resume=not args.no_resume,
            retry_failed=args.retry_failed,
            limit=args.limit,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
