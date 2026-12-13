"""Reproduce the manuscript's 100-configuration closed-loop check across candidate subsets and meshes."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from checkpoint_db import CheckpointDB  # noqa: E402
from run_campaign import run_experiment_tasks  # noqa: E402
from rf_trap_forward.absolute_validation import wolfram_to_fem_absolute_displacements_m  # noqa: E402


STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent

MANUSCRIPT_TARGET = {
    "mean_um": 84.786605,
    "median_um": 68.877023,
    "p95_um": 212.973146,
    "max_um": 536.915770,
}


def main() -> int:
    dataset_path = REPO_ROOT / "validation_results" / "generated_dataset_merged_51974" / "synthetic_clean_ml.csv"
    model_path = REPO_ROOT / "validation_results" / "inverse_model_merged_51974" / "mlp.joblib"
    cands_path = STAGE2_DIR / "configs" / "exp_f_repro_100_candidates.json"
    db_path = STAGE2_DIR / "checkpoints" / "stage02.sqlite"
    out_dir = STAGE2_DIR / "results" / "forward_consistency"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path).set_index("sample_id")
    mlp = joblib.load(model_path)
    cands = json.loads(cands_path.read_text(encoding="utf-8"))
    m_cols = [f"min{k}_{ax}_m" for k in range(1, 4) for ax in ("x", "y")]

    runs = [
        ("rng42_full_dataset_100", 0.500, "2ad37a6_hist"),
        ("rng42_full_dataset_100", 0.100, "104eb11_curr"),
        ("test_split_first_100", 0.500, "2ad37a6_hist"),
        ("test_split_first_100", 0.100, "104eb11_curr"),
    ]

    summary_out: dict[str, Any] = {"manuscript_reported": MANUSCRIPT_TARGET, "runs": {}}

    for subset_name, h_mm, mesh_tag in runs:
        exp_id = f"exp_f_repro_{subset_name}_{mesh_tag}"
        sids = cands[subset_name]
        tasks = []
        for sid in sids:
            row = df.loc[sid]
            true_min = row[m_cols].to_numpy(dtype=float).reshape(3, 2)
            pred_w = mlp.predict(true_min.reshape(1, 6))[0].reshape(4, 2)
            pred_f = wolfram_to_fem_absolute_displacements_m(pred_w)
            payload: dict[str, Any] = {
                "task_type": "forward_consistency",
                "fem_displacements_m": pred_f.tolist(),
                "true_minima_m": true_min.tolist(),
                "solver_mode": "auto",
            }
            if h_mm == 0.500:
                payload["electrode_boundary_mesh_size_mm"] = 0.50
                payload["outer_mesh_size_mm"] = 2.0
                payload["mesh_size_min_m"] = 250.0e-6
                payload["mesh_size_max_m"] = 2.0e-3
            tasks.append(
                {
                    "experiment_id": exp_id,
                    "config_id": sid,
                    "mesh_mm": h_mm,
                    "drive_mode": "in_phase",
                    "model_id": "mlp_51974",
                    "payload": payload,
                }
            )

        with CheckpointDB(db_path) as db:
            db.register_tasks(tasks)

        run_experiment_tasks(
            db_path=db_path,
            progress_path=STAGE2_DIR / "progress.json",
            log_path=STAGE2_DIR / "logs" / "campaign.log",
            experiment_id=exp_id,
            workers=6,
            mesh_mm=h_mm,
            resume=True,
        )

        with CheckpointDB(db_path) as db:
            comp = db.get_completed_results(exp_id)

        all_errs = []
        n_three = 0
        for item in comp:
            res = item["result"]
            if res.get("status") == "accepted" and "match_vs_true" in res:
                n_three += 1
                all_errs.extend(res["match_vs_true"]["distances_um"])

        arr = np.asarray(all_errs, dtype=float)
        summary_out["runs"][exp_id] = {
            "subset": subset_name,
            "h_mm": h_mm,
            "mesh_tag": mesh_tag,
            "attempted": len(comp),
            "accepted_three_minima": n_three,
            "matched_points": int(arr.size),
            "mean_um": float(np.mean(arr)) if arr.size else None,
            "median_um": float(np.median(arr)) if arr.size else None,
            "p95_um": float(np.percentile(arr, 95.0)) if arr.size else None,
            "max_um": float(np.max(arr)) if arr.size else None,
        }

    (out_dir / "repro_100_summary.json").write_text(
        json.dumps(summary_out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
