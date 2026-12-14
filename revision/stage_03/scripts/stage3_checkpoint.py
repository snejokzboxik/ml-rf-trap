"""SQLite WAL single-writer checkpointing and progress tracking for Stage 3."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


VALID_STATES = ("pending", "running", "completed", "failed", "pending_retry")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_stage3_task_key(
    experiment_id: str,
    config_id: int | str,
    protocol_version: str,
    mesh_mm: float,
    drive_mode: str = "both_reused",
) -> str:
    return f"{experiment_id}|proto={protocol_version}|cfg={config_id}|h={mesh_mm:.4f}|{drive_mode}"


class Stage3CheckpointDB:
    """Persistent single-writer SQLite task DB tracking Section 10 metadata."""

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
                    protocol_version TEXT NOT NULL,
                    mesh_mm REAL NOT NULL,
                    drive_mode TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    state TEXT NOT NULL CHECK (state IN ('pending','running','completed','failed','pending_retry')),
                    solver_status TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 2,
                    worker_pid INTEGER,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    runtime_seconds REAL,
                    result_location TEXT,
                    result_json TEXT,
                    error_type TEXT,
                    error_message TEXT
                );
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_s3_tasks_exp_state ON tasks (experiment_id, state);"
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS failure_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_key TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    retry_count INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    error_message TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Stage3CheckpointDB":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def register_tasks(self, tasks: Iterable[dict[str, Any]]) -> int:
        now = utc_now_iso()
        rows = []
        for t in tasks:
            exp_id = str(t["experiment_id"])
            cfg_id = str(t["config_id"])
            proto = str(t.get("protocol_version", "stage3_v1"))
            mesh_mm = float(t["mesh_mm"])
            drive_mode = str(t.get("drive_mode", "both_reused"))
            key = t.get("task_key", make_stage3_task_key(exp_id, cfg_id, proto, mesh_mm, drive_mode))
            payload_json = json.dumps(t["payload"], allow_nan=False)
            max_retries = int(t.get("max_retries", 2))
            result_loc = str(t.get("result_location", "inline_sqlite"))
            rows.append(
                (key, exp_id, cfg_id, proto, mesh_mm, drive_mode, payload_json, "pending", 0, max_retries, now, result_loc)
            )
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO tasks (
                    task_key, experiment_id, config_id, protocol_version, mesh_mm, drive_mode,
                    payload_json, state, retry_count, max_retries, created_at, result_location
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
            return int(cur.rowcount)

    def recover_interrupted(self, experiment_id: str | None = None) -> int:
        with self.conn:
            if experiment_id is None:
                cur = self.conn.execute(
                    "UPDATE tasks SET state = 'pending', worker_pid = NULL WHERE state IN ('running', 'pending_retry');"
                )
            else:
                cur = self.conn.execute(
                    "UPDATE tasks SET state = 'pending', worker_pid = NULL WHERE experiment_id = ? AND state IN ('running', 'pending_retry');",
                    (experiment_id,),
                )
            return int(cur.rowcount)

    def retry_failed(self, experiment_id: str | None = None) -> int:
        with self.conn:
            if experiment_id is None:
                cur = self.conn.execute(
                    "UPDATE tasks SET state = 'pending', worker_pid = NULL, max_retries = retry_count + 1 WHERE state = 'failed';"
                )
            else:
                cur = self.conn.execute(
                    "UPDATE tasks SET state = 'pending', worker_pid = NULL, max_retries = retry_count + 1 WHERE experiment_id = ? AND state = 'failed';",
                    (experiment_id,),
                )
            return int(cur.rowcount)

    def fetch_pending(
        self,
        experiment_id: str,
        *,
        protocol_version: str | None = None,
        mesh_mm: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["experiment_id = ?", "state IN ('pending', 'pending_retry')"]
        params: list[Any] = [experiment_id]
        if protocol_version is not None:
            clauses.append("protocol_version = ?")
            params.append(protocol_version)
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
                "UPDATE tasks SET state = 'running', retry_count = retry_count + 1, worker_pid = ?, started_at = ? WHERE task_key = ?;",
                (worker_pid, now, task_key),
            )

    def save_completed(
        self,
        task_key: str,
        result_dict: dict[str, Any],
        runtime_seconds: float,
        result_location: str = "inline_sqlite",
    ) -> None:
        now = utc_now_iso()
        solver_status = str(result_dict.get("solver_status", "unknown"))
        res_json = json.dumps(result_dict, allow_nan=True)
        with self.conn:
            self.conn.execute(
                """
                UPDATE tasks
                SET state = 'completed', solver_status = ?, finished_at = ?,
                    runtime_seconds = ?, result_location = ?, result_json = ?,
                    error_type = NULL, error_message = NULL
                WHERE task_key = ?;
                """,
                (solver_status, now, float(runtime_seconds), result_location, res_json, task_key),
            )

    def save_failed(
        self,
        task_key: str,
        error_type: str,
        error_message: str,
        runtime_seconds: float = 0.0,
    ) -> str:
        now = utc_now_iso()
        row = self.conn.execute(
            "SELECT experiment_id, retry_count, max_retries FROM tasks WHERE task_key = ?;",
            (task_key,),
        ).fetchone()
        if row is None:
            return "missing"
        new_state = "pending_retry" if int(row["retry_count"]) <= int(row["max_retries"]) else "failed"
        with self.conn:
            self.conn.execute(
                """
                UPDATE tasks
                SET state = ?, solver_status = 'exception', finished_at = ?, runtime_seconds = ?,
                    error_type = ?, error_message = ?
                WHERE task_key = ?;
                """,
                (new_state, now, float(runtime_seconds), error_type, error_message[:2000], task_key),
            )
            self.conn.execute(
                """
                INSERT INTO failure_log (task_key, experiment_id, retry_count, timestamp, error_type, error_message)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (task_key, row["experiment_id"], int(row["retry_count"]), now, error_type, error_message[:2000]),
            )
        return new_state

    def summary(self, experiment_id: str | None = None) -> dict[str, Any]:
        where = "" if experiment_id is None else "WHERE experiment_id = ?"
        params = () if experiment_id is None else (experiment_id,)
        cur = self.conn.execute(
            f"SELECT state, COUNT(*) AS cnt, COALESCE(SUM(runtime_seconds), 0.0) AS sum_rt FROM tasks {where} GROUP BY state;",
            params,
        )
        counts = {s: 0 for s in VALID_STATES}
        sum_rt = 0.0
        for r in cur.fetchall():
            counts[r["state"]] = int(r["cnt"])
            sum_rt += float(r["sum_rt"] or 0.0)
        total = sum(counts.values())
        completed = counts["completed"]
        remaining = counts["pending"] + counts["running"] + counts["pending_retry"]
        pct = round(100.0 * completed / total, 2) if total > 0 else 0.0
        return {
            "total": total,
            **counts,
            "remaining": remaining,
            "completion_pct": pct,
            "sum_task_runtime_s": round(sum_rt, 3),
        }

    def get_completed_results(
        self,
        experiment_id: str,
        *,
        protocol_version: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["experiment_id = ?", "state = 'completed'"]
        params: list[Any] = [experiment_id]
        if protocol_version is not None:
            clauses.append("protocol_version = ?")
            params.append(protocol_version)
        cur = self.conn.execute(
            f"SELECT task_key, config_id, protocol_version, mesh_mm, drive_mode, finished_at, runtime_seconds, payload_json, result_json FROM tasks WHERE {' AND '.join(clauses)} ORDER BY rowid ASC;",
            params,
        )
        out = []
        for r in cur.fetchall():
            out.append(
                {
                    "task_key": r["task_key"],
                    "config_id": r["config_id"],
                    "protocol_version": r["protocol_version"],
                    "mesh_mm": float(r["mesh_mm"]),
                    "drive_mode": r["drive_mode"],
                    "finished_at": r["finished_at"],
                    "runtime_seconds": float(r["runtime_seconds"] or 0.0),
                    "payload": json.loads(r["payload_json"]),
                    "result": json.loads(r["result_json"]),
                }
            )
        return out

    def export_progress_json(
        self,
        progress_path: str | Path,
        *,
        active_workers: int = 0,
        session_elapsed_s: float = 0.0,
        session_completed_count: int = 0,
        active_experiment: str | None = None,
    ) -> dict[str, Any]:
        overall = self.summary()
        exp_rows = self.conn.execute("SELECT DISTINCT experiment_id FROM tasks ORDER BY experiment_id;").fetchall()
        per_exp = {r["experiment_id"]: self.summary(r["experiment_id"]) for r in exp_rows}
        throughput = (session_completed_count / session_elapsed_s * 60.0) if session_elapsed_s > 0.5 and session_completed_count > 0 else 0.0
        rem_tasks = per_exp[active_experiment]["remaining"] if active_experiment and active_experiment in per_exp else overall["remaining"]
        eta_s = round(rem_tasks / (throughput / 60.0), 1) if throughput > 0 else None

        cpu_pct = float(psutil.cpu_percent(interval=None)) if psutil else None
        vm = psutil.virtual_memory() if psutil else None
        payload = {
            "updated_at_utc": utc_now_iso(),
            "active_experiment": active_experiment,
            "active_workers": int(active_workers),
            "overall": overall,
            "experiments": per_exp,
            "session_elapsed_seconds": round(session_elapsed_s, 2),
            "session_completed_count": int(session_completed_count),
            "session_throughput_tasks_per_min": round(throughput, 2),
            "estimated_remaining_seconds": eta_s,
            "cpu_percent": cpu_pct,
            "ram_used_gb": round((vm.total - vm.available) / (1024.0**3), 3) if vm else None,
            "ram_total_gb": round(vm.total / (1024.0**3), 3) if vm else None,
            "ram_percent": float(vm.percent) if vm else None,
        }
        p = Path(progress_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
        return payload
