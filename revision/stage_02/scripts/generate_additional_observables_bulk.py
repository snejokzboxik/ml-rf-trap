"""Extensible resumable pipeline for generating 8-input / 8-output opposite-phase datasets.

Preserves the original ``split_inverse_dataset(test_size=0.2, random_state=42)``
train/test partition so subsequent 6-input vs 8-input ML models never train and
evaluate on overlapping configurations.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from checkpoint_db import CheckpointDB  # noqa: E402
from run_campaign import run_experiment_tasks  # noqa: E402
from rf_trap_forward.inverse_training import load_inverse_dataset, split_inverse_dataset  # noqa: E402


STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 8-input (in-phase + opposite-phase) observables with split preservation."
    )
    parser.add_argument("--n-train", type=int, default=4000, help="Number of train rows to sample.")
    parser.add_argument("--n-test", type=int, default=1000, help="Number of held-out test rows to sample.")
    parser.add_argument("--seed", type=int, default=20260301)
    parser.add_argument("--mesh-mm", type=float, default=0.100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--db", type=Path, default=STAGE2_DIR / "checkpoints" / "additional_obs_bulk.sqlite")
    parser.add_argument("--out-dir", type=Path, default=STAGE2_DIR / "results" / "additional_observables")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args(argv)

    dataset_path = REPO_ROOT / "validation_results" / "generated_dataset_merged_51974" / "synthetic_clean_ml.csv"
    df = pd.read_csv(dataset_path)
    ds = load_inverse_dataset(dataset_path)
    split = split_inverse_dataset(ds, test_size=0.2, random_state=42)

    rng = np.random.default_rng(args.seed)
    tr_pick = np.sort(rng.choice(split.train_indices, size=min(args.n_train, split.train_indices.size), replace=False))
    te_pick = np.sort(rng.choice(split.test_indices, size=min(args.n_test, split.test_indices.size), replace=False))

    exp_id = f"exp_i_bulk_{args.n_train}_{args.n_test}_h{args.mesh_mm:.3f}"
    if not args.export_only:
        tasks: list[dict[str, Any]] = []
        for split_name, indices in (("train", tr_pick), ("test", te_pick)):
            for idx in indices:
                r = df.iloc[int(idx)]
                sid = int(r["sample_id"])
                fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
                tasks.append(
                    {
                        "experiment_id": exp_id,
                        "config_id": sid,
                        "mesh_mm": args.mesh_mm,
                        "drive_mode": "both_reused",
                        "payload": {
                            "task_type": "fem_eval",
                            "fem_displacements_m": fem,
                            "solver_mode": "direct_splu",
                            "compute_in_phase": True,
                            "compute_opposite_phase": True,
                            "extract_hessians": True,
                            "split": split_name,
                        },
                    }
                )
        with CheckpointDB(args.db) as db:
            db.register_tasks(tasks)
        run_experiment_tasks(
            db_path=args.db,
            progress_path=args.out_dir / "bulk_progress.json",
            log_path=args.out_dir / "bulk_campaign.log",
            experiment_id=exp_id,
            workers=args.workers,
            mesh_mm=args.mesh_mm,
            resume=True,
        )

    # Export Parquet & CSV
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with CheckpointDB(args.db) as db:
        completed = db.get_completed_results(exp_id)
    if completed:
        sid_map = df.set_index("sample_id")
        rows = []
        for item in completed:
            sid = int(item["config_id"])
            res = item["result"]
            in_ph = res.get("in_phase", {})
            opp = res.get("opposite_phase", {})
            src = sid_map.loc[sid]
            row: dict[str, Any] = {
                "sample_id": sid,
                "split": item["payload"]["split"],
                "mesh_mm": float(item["mesh_mm"]),
                "in_phase_status": in_ph.get("status", res.get("status")),
                "opp_phase_status": opp.get("status", "missing"),
            }
            for k in range(1, 5):
                for ax in ("x", "y"):
                    row[f"w{k}_d{ax}_m"] = float(src[f"w{k}_d{ax}_m"])
                    row[f"f{k}_d{ax}_m"] = float(src[f"f{k}_d{ax}_m"])
            in_mins = in_ph.get("minima_m", [])
            for k in range(1, 4):
                row[f"in_min{k}_x_m"] = float(in_mins[k - 1][0]) if len(in_mins) == 3 else np.nan
                row[f"in_min{k}_y_m"] = float(in_mins[k - 1][1]) if len(in_mins) == 3 else np.nan
            opp_mins = opp.get("minima_m", [])
            row["opp_min_x_m"] = float(opp_mins[0][0]) if len(opp_mins) == 1 else np.nan
            row["opp_min_y_m"] = float(opp_mins[0][1]) if len(opp_mins) == 1 else np.nan
            rows.append(row)
        out_df = pd.DataFrame(rows)
        out_df.to_parquet(args.out_dir / f"{exp_id}.parquet", index=False)
        out_df.to_csv(args.out_dir / f"{exp_id}.csv", index=False)
        print(f"Exported {len(out_df)} bulk observable rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
