"""SQLite WAL single-writer checkpointing and progress reporting for Stage 2."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


VALID_STATES = ("pending", "running", "completed", "failed", "pending_retry")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def make_task_key(
    experiment_id: str,
    config_id: int | str,
    mesh_mm: float,
    drive_mode: str = "in_phase",
    noise_sigma_um: float = 0.0,
    noise_rep: int = 0,
    model_id: str = "none",
) -> str:
    """Construct the canonical unique task identifier."""
    return (
        f"{experiment_id}|cfg={config_id}|h={mesh_mm:.4f}|"
        f"{drive_mode}|sig={noise_sigma_um:.1f}|rep={noise_rep}|model={model_id}"
    )


class CheckpointDB:
    """Persistent single-writer SQLite task queue and result store."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.execute("PRAGMA busy_timeout=60000;")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_key TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    config_id TEXT NOT NULL,
                    mesh_mm REAL NOT NULL,
                    drive_mode TEXT NOT NULL,
                    noise_sigma_um REAL NOT NULL,
                    noise_rep INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    state TEXT NOT NULL CHECK (state IN ('pending','running','completed','failed','pending_retry')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 2,
                    worker_pid INTEGER,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    runtime_seconds REAL,
                    result_json TEXT,
                    error_type TEXT,
                    error_message TEXT
                );
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_exp_state ON tasks (experiment_id, state);"
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS failure_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_key TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    error_message TEXT NOT NULL
                );
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS campaign_meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CheckpointDB":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def register_tasks(self, tasks: Iterable[dict[str, Any]]) -> int:
        """Insert tasks with INSERT OR IGNORE so completed/existing tasks are never duplicated."""
        now = utc_now_iso()
        rows = []
        for t in tasks:
            exp_id = str(t["experiment_id"])
            cfg_id = str(t["config_id"])
            mesh_mm = float(t["mesh_mm"])
            drive_mode = str(t.get("drive_mode", "in_phase"))
            noise_sigma_um = float(t.get("noise_sigma_um", 0.0))
            noise_rep = int(t.get("noise_rep", 0))
            model_id = str(t.get("model_id", "none"))
            key = t.get(
                "task_key",
                make_task_key(
                    exp_id, cfg_id, mesh_mm, drive_mode, noise_sigma_um, noise_rep, model_id
                ),
            )
            payload_json = json.dumps(t["payload"], allow_nan=False)
            max_retries = int(t.get("max_retries", 2))
            rows.append(
                (
                    key,
                    exp_id,
                    cfg_id,
                    mesh_mm,
                    drive_mode,
                    noise_sigma_um,
                    noise_rep,
                    model_id,
                    payload_json,
                    "pending",
                    0,
                    max_retries,
                    now,
                )
            )
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO tasks (
                    task_key, experiment_id, config_id, mesh_mm, drive_mode,
                    noise_sigma_um, noise_rep, model_id, payload_json,
                    state, attempts, max_retries, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
            return int(cur.rowcount)

    def recover_interrupted(self, experiment_id: str | None = None) -> int:
        """Reset any tasks left in 'running' or 'pending_retry' back to 'pending' on restart."""
        with self.conn:
            if experiment_id is None:
                cur = self.conn.execute(
                    """
                    UPDATE tasks
                    SET state = 'pending', worker_pid = NULL
                    WHERE state IN ('running', 'pending_retry');
                    """
                )
            else:
                cur = self.conn.execute(
                    """
                    UPDATE tasks
                    SET state = 'pending', worker_pid = NULL
                    WHERE experiment_id = ? AND state IN ('running', 'pending_retry');
                    """,
                    (experiment_id,),
                )
            return int(cur.rowcount)

    def retry_failed(self, experiment_id: str | None = None) -> int:
        """Reset permanently failed tasks back to pending for explicit retry."""
        with self.conn:
            if experiment_id is None:
                cur = self.conn.execute(
                    """
                    UPDATE tasks
                    SET state = 'pending', worker_pid = NULL, max_retries = attempts + 1
                    WHERE state = 'failed';
                    """
                )
            else:
                cur = self.conn.execute(
                    """
                    UPDATE tasks
                    SET state = 'pending', worker_pid = NULL, max_retries = attempts + 1
                    WHERE experiment_id = ? AND state = 'failed';
                    """,
                    (experiment_id,),
                )
            return int(cur.rowcount)

    def fetch_pending(
        self,
        experiment_id: str,
        *,
        mesh_mm: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch pending/pending_retry tasks ordered deterministically."""
        clauses = ["experiment_id = ?", "state IN ('pending', 'pending_retry')"]
        params: list[Any] = [experiment_id]
        if mesh_mm is not None:
            clauses.append("ABS(mesh_mm - ?) < 1e-9")
            params.append(float(mesh_mm))
        sql = f"SELECT * FROM tasks WHERE {' AND '.join(clauses)} ORDER BY rowid ASC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        cur = self.conn.execute(sql, params)
        out = []
        for row in cur.fetchall():
            d = dict(row)
            d["payload"] = json.loads(d["payload_json"])
            out.append(d)
        return out

    def mark_running(self, task_key: str, worker_pid: int | None = None) -> None:
        now = utc_now_iso()
        with self.conn:
            self.conn.execute(
                """
                UPDATE tasks
                SET state = 'running', attempts = attempts + 1, worker_pid = ?, started_at = ?
                WHERE task_key = ?;
                """,
                (worker_pid, now, task_key),
            )

    def save_completed(self, task_key: str, result_dict: dict[str, Any], runtime_seconds: float) -> None:
        now = utc_now_iso()
        result_json = json.dumps(result_dict, allow_nan=True)
        with self.conn:
            self.conn.execute(
                """
                UPDATE tasks
                SET state = 'completed',
                    finished_at = ?,
                    runtime_seconds = ?,
                    result_json = ?,
                    error_type = NULL,
                    error_message = NULL
                WHERE task_key = ?;
                """,
                (now, float(runtime_seconds), result_json, task_key),
            )

    def save_failed(
        self,
        task_key: str,
        error_type: str,
        error_message: str,
        *,
        runtime_seconds: float = 0.0,
        permanent: bool = False,
    ) -> str:
        now = utc_now_iso()
        row = self.conn.execute(
            "SELECT experiment_id, attempts, max_retries FROM tasks WHERE task_key = ?;",
            (task_key,),
        ).fetchone()
        if row is None:
            return "failed"
        exp_id = str(row["experiment_id"])
        attempts = int(row["attempts"])
        max_retries = int(row["max_retries"])
        new_state = "failed" if (permanent or attempts >= max_retries) else "pending_retry"
        with self.conn:
            self.conn.execute(
                """
                UPDATE tasks
                SET state = ?,
                    finished_at = ?,
                    runtime_seconds = ?,
                    error_type = ?,
                    error_message = ?
                WHERE task_key = ?;
                """,
                (new_state, now, float(runtime_seconds), error_type, error_message, task_key),
            )
            self.conn.execute(
                """
                INSERT INTO failure_log (task_key, experiment_id, attempt, timestamp, error_type, error_message)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (task_key, exp_id, attempts, now, error_type, error_message),
            )
        return new_state

    def get_completed_results(
        self,
        experiment_id: str,
        *,
        mesh_mm: float | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["experiment_id = ?", "state = 'completed'"]
        params: list[Any] = [experiment_id]
        if mesh_mm is not None:
            clauses.append("ABS(mesh_mm - ?) < 1e-9")
            params.append(float(mesh_mm))
        sql = f"SELECT * FROM tasks WHERE {' AND '.join(clauses)} ORDER BY rowid ASC;"
        rows = self.conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d["payload_json"])
            d["result"] = json.loads(d["result_json"]) if d["result_json"] else None
            out.append(d)
        return out

    def get_all_tasks(self, experiment_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM tasks WHERE experiment_id = ? ORDER BY rowid ASC;",
            (experiment_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d["payload_json"])
            d["result"] = json.loads(d["result_json"]) if d["result_json"] else None
            out.append(d)
        return out

    def get_summary_by_experiment(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT experiment_id,
                   state,
                   COUNT(*) AS cnt,
                   COALESCE(SUM(runtime_seconds), 0.0) AS sum_rt
            FROM tasks
            GROUP BY experiment_id, state
            ORDER BY experiment_id ASC;
            """
        ).fetchall()
        summary: dict[str, dict[str, Any]] = {}
        for r in rows:
            exp = str(r["experiment_id"])
            entry = summary.setdefault(
                exp,
                {
                    "total": 0,
                    "pending": 0,
                    "running": 0,
                    "completed": 0,
                    "failed": 0,
                    "pending_retry": 0,
                    "sum_task_runtime_s": 0.0,
                },
            )
            st = str(r["state"])
            cnt = int(r["cnt"])
            entry[st] = cnt
            entry["total"] += cnt
            entry["sum_task_runtime_s"] += float(r["sum_rt"])
        for exp, entry in summary.items():
            tot = max(1, entry["total"])
            entry["remaining"] = entry["pending"] + entry["running"] + entry["pending_retry"]
            entry["completion_pct"] = round(100.0 * entry["completed"] / tot, 2)
        return summary

    def export_progress_json(
        self,
        progress_path: str | Path,
        *,
        active_workers: int = 0,
        session_elapsed_s: float = 0.0,
        session_completed_count: int = 0,
        active_experiment: str | None = None,
    ) -> dict[str, Any]:
        """Atomically write progress.json with live throughput, ETA, CPU, and RAM stats."""
        by_exp = self.get_summary_by_experiment()
        total_tasks = sum(v["total"] for v in by_exp.values())
        completed_tasks = sum(v["completed"] for v in by_exp.values())
        failed_tasks = sum(v["failed"] for v in by_exp.values())
        remaining_tasks = sum(v["remaining"] for v in by_exp.values())

        throughput_per_min = (
            (60.0 * session_completed_count / session_elapsed_s)
            if session_elapsed_s > 0.5 and session_completed_count > 0
            else 0.0
        )
        eta_seconds = None
        if active_experiment and active_experiment in by_exp and throughput_per_min > 0:
            rem_exp = by_exp[active_experiment]["remaining"]
            eta_seconds = round(60.0 * rem_exp / throughput_per_min, 1)
        elif throughput_per_min > 0 and remaining_tasks > 0:
            eta_seconds = round(60.0 * remaining_tasks / throughput_per_min, 1)

        cpu_pct = psutil.cpu_percent(interval=None) if psutil else None
        mem = psutil.virtual_memory() if psutil else None
        payload = {
            "updated_at": utc_now_iso(),
            "active_experiment": active_experiment,
            "active_workers": active_workers,
            "session_elapsed_seconds": round(session_elapsed_s, 2),
            "session_completed_count": session_completed_count,
            "session_throughput_tasks_per_min": round(throughput_per_min, 2),
            "estimated_remaining_seconds": eta_seconds,
            "cpu_utilization_pct": cpu_pct,
            "ram_used_gb": round(mem.used / (1024**3), 2) if mem else None,
            "ram_total_gb": round(mem.total / (1024**3), 2) if mem else None,
            "ram_percent": mem.percent if mem else None,
            "overall": {
                "total": total_tasks,
                "completed": completed_tasks,
                "remaining": remaining_tasks,
                "failed": failed_tasks,
                "completion_pct": round(100.0 * completed_tasks / max(1, total_tasks), 2),
            },
            "experiments": by_exp,
        }
        p = Path(progress_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_suffix(p.suffix + ".part")
        with part.open("w", encoding="utf-8", newline="") as f:
            f.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        part.replace(p)
        return payload
