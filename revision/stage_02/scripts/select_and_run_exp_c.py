"""Select 10 representative/challenging configurations from Exp B and run Exp C (h=0.0125 mm)."""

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

import numpy as np
import pandas as pd

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from checkpoint_db import CheckpointDB  # noqa: E402
from fem_core import match_minima_optimal  # noqa: E402
from run_campaign import run_experiment_tasks  # noqa: E402


STAGE2_DIR = Path(__file__).resolve().parent.parent


def select_exp_c_configs(db: CheckpointDB) -> pd.DataFrame:
    """Deterministically select 10 configs from Exp B:
    - 4 typical (near median 0.050 vs 0.025 discrepancy & typical separation >= 2.5 mm)
    - 3 near-threshold (smallest accepted separation in Stratum 1)
    - 3 largest (0.050 vs 0.025 mm) mean discrepancies
    """
    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv").set_index("sample_id")
    by_cfg: dict[int, dict[float, dict[str, Any]]] = {}
    for item in db.get_completed_results("exp_b_mesh_conv"):
        sid = int(item["config_id"])
        h = round(float(item["mesh_mm"]), 4)
        by_cfg.setdefault(sid, {})[h] = item["result"]

    rows = []
    for sid, res_map in by_cfg.items():
        if not all(h in res_map for h in (0.100, 0.050, 0.025)):
            continue
        r100 = res_map[0.100]
        r050 = res_map[0.050]
        r025 = res_map[0.025]
        if any(r.get("status") != "accepted" for r in (r100, r050, r025)):
            continue
        m100 = np.array(r100["in_phase"]["minima_m"], dtype=float)
        m050 = np.array(r050["in_phase"]["minima_m"], dtype=float)
        m025 = np.array(r025["in_phase"]["minima_m"], dtype=float)
        d_100_050 = match_minima_optimal(m100, m050)
        d_050_025 = match_minima_optimal(m050, m025)
        d_100_025 = match_minima_optimal(m100, m025)
        rows.append(
            {
                "sample_id": sid,
                "stratum": str(exp_a.loc[sid, "stratum"]),
                "min_pairwise_distance_mm": 1000.0 * float(r025["in_phase"]["min_pairwise_distance_m"]),
                "disc_100_050_mean_um": d_100_050["mean_um"],
                "disc_050_025_mean_um": d_050_025["mean_um"],
                "disc_050_025_max_um": d_050_025["max_um"],
                "disc_100_025_mean_um": d_100_025["mean_um"],
            }
        )

    df = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
    selected_ids: list[int] = []
    reasons: dict[int, str] = {}

    # 3 largest 0.050 vs 0.025 mean discrepancies
    top3 = df.sort_values(["disc_050_025_mean_um", "sample_id"], ascending=[False, True]).head(3)
    for sid in top3["sample_id"]:
        sid_i = int(sid)
        selected_ids.append(sid_i)
        reasons[sid_i] = "largest_050_vs_025_discrepancy"

    # 3 near-threshold (smallest separation not already selected)
    near = df[~df["sample_id"].isin(selected_ids)].sort_values(["min_pairwise_distance_mm", "sample_id"]).head(3)
    for sid in near["sample_id"]:
        sid_i = int(sid)
        selected_ids.append(sid_i)
        reasons[sid_i] = "near_threshold_small_separation"

    # 4 typical (separation >= 2.5 mm, closest to median 0.050 vs 0.025 discrepancy)
    med_disc = float(df["disc_050_025_mean_um"].median())
    typ_pool = df[(~df["sample_id"].isin(selected_ids)) & (df["min_pairwise_distance_mm"] >= 2.5)].copy()
    typ_pool["dist_to_med"] = np.abs(typ_pool["disc_050_025_mean_um"] - med_disc)
    typ4 = typ_pool.sort_values(["dist_to_med", "sample_id"]).head(4)
    for sid in typ4["sample_id"]:
        sid_i = int(sid)
        selected_ids.append(sid_i)
        reasons[sid_i] = "typical_median_discrepancy"

    sel_df = df[df["sample_id"].isin(selected_ids)].copy()
    sel_df["selection_criterion"] = sel_df["sample_id"].map(reasons)
    sel_df = sel_df.sort_values(["selection_criterion", "sample_id"]).reset_index(drop=True)
    return sel_df


def main() -> int:
    db_path = STAGE2_DIR / "checkpoints" / "stage02.sqlite"
    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv").set_index("sample_id")

    with CheckpointDB(db_path) as db:
        sel_df = select_exp_c_configs(db)
        sel_path = STAGE2_DIR / "configs" / "exp_c_selected_10.csv"
        sel_df.to_csv(sel_path, index=False)
        print("Selected 10 Exp C configurations:")
        print(sel_df.to_string(index=False), flush=True)

        tasks = []
        for _, r in sel_df.iterrows():
            sid = int(r["sample_id"])
            src = exp_a.loc[sid]
            fem = [[float(src[f"f{k}_dx_m"]), float(src[f"f{k}_dy_m"])] for k in range(1, 5)]
            tasks.append(
                {
                    "experiment_id": "exp_c_fine_mesh",
                    "config_id": sid,
                    "mesh_mm": 0.0125,
                    "drive_mode": "in_phase",
                    "payload": {
                        "task_type": "fem_eval",
                        "fem_displacements_m": fem,
                        "solver_mode": "amg_cg",
                        "compute_in_phase": True,
                        "compute_opposite_phase": False,
                        "extract_hessians": False,
                    },
                }
            )
        inserted = db.register_tasks(tasks)
        print(f"Registered exp_c_fine_mesh tasks: {inserted}", flush=True)

    run_experiment_tasks(
        db_path=db_path,
        progress_path=STAGE2_DIR / "progress.json",
        log_path=STAGE2_DIR / "logs" / "campaign.log",
        experiment_id="exp_c_fine_mesh",
        workers=1,
        mesh_mm=0.0125,
        resume=True,
        progress_interval_tasks=1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
