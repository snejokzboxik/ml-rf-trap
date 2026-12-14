"""Mesh provenance audit across all four source-seed groups plus paired h=0.500 vs h=0.100 checks."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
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
from fem_core import evaluate_fem_configuration, match_minima_optimal  # noqa: E402
from run_campaign import run_experiment_tasks  # noqa: E402


STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent
AUDIT_SEED = 20260206


def select_30_across_seeds(dataset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    rng = np.random.default_rng(AUDIT_SEED)
    parts = []
    # Seed 20260721 has two sample_id blocks (1..5000 and 25001..29995): sample 4 from each
    s1_a = df[(df["seed"] == 20260721) & (df["sample_id"] <= 5000)]
    s1_b = df[(df["seed"] == 20260721) & (df["sample_id"] >= 25001)]
    parts.append(s1_a.iloc[np.sort(rng.choice(len(s1_a), size=4, replace=False))].assign(seed_segment="20260721_part1"))
    parts.append(s1_b.iloc[np.sort(rng.choice(len(s1_b), size=4, replace=False))].assign(seed_segment="20260721_part2"))

    for seed_val, count in [(20260723, 8), (20260725, 6), (31415, 8)]:
        sub = df[df["seed"] == seed_val]
        parts.append(sub.iloc[np.sort(rng.choice(len(sub), size=count, replace=False))].assign(seed_segment=str(seed_val)))

    sel = pd.concat(parts, ignore_index=True)
    assert len(sel) == 30 and sel["sample_id"].nunique() == 30
    return sel


def register_30_audit_tasks(db: CheckpointDB, sel_df: pd.DataFrame) -> int:
    tasks: list[dict[str, Any]] = []
    for idx, r in sel_df.iterrows():
        sid = int(r["sample_id"])
        fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]

        # 1. Historical 2ad37a6 settings: central=0.500, elec=0.500, outer=2.0, MeshSizeMin=250um, MeshSizeMax=2.0mm
        tasks.append(
            {
                "experiment_id": "exp_prov_30",
                "config_id": sid,
                "mesh_mm": 0.500,
                "drive_mode": "hist_2ad37a6",
                "payload": {
                    "task_type": "fem_eval",
                    "fem_displacements_m": fem,
                    "electrode_boundary_mesh_size_mm": 0.50,
                    "outer_mesh_size_mm": 2.0,
                    "mesh_size_min_m": 250.0e-6,
                    "mesh_size_max_m": 2.0e-3,
                    "solver_mode": "direct_splu",
                },
            }
        )
        # 2. Manuscript / 104eb11 settings: central=0.100, elec=0.100, MeshSizeMin=100um, MeshSizeMax=1.0mm
        tasks.append(
            {
                "experiment_id": "exp_prov_30",
                "config_id": sid,
                "mesh_mm": 0.100,
                "drive_mode": "curr_104eb11",
                "payload": {
                    "task_type": "fem_eval",
                    "fem_displacements_m": fem,
                    "electrode_boundary_mesh_size_mm": 0.10,
                    "outer_mesh_size_mm": 2.0,
                    "mesh_size_min_m": 100.0e-6,
                    "mesh_size_max_m": 1.0e-3,
                    "solver_mode": "direct_splu",
                },
            }
        )
    # 3. Also test intermediate 76c82f9 (central=0.500, elec=0.500, MeshSizeMin=100um, MeshSizeMax=1.0mm) on 2 per seed (8 configs)
    for _, grp in sel_df.groupby("seed", sort=False):
        for _, r in grp.iloc[:2].iterrows():
            sid = int(r["sample_id"])
            fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
            tasks.append(
                {
                    "experiment_id": "exp_prov_30",
                    "config_id": sid,
                    "mesh_mm": 0.500,
                    "drive_mode": "interm_76c82f9",
                    "payload": {
                        "task_type": "fem_eval",
                        "fem_displacements_m": fem,
                        "electrode_boundary_mesh_size_mm": 0.50,
                        "outer_mesh_size_mm": 2.0,
                        "mesh_size_min_m": 100.0e-6,
                        "mesh_size_max_m": 1.0e-3,
                        "solver_mode": "direct_splu",
                    },
                }
            )
    return db.register_tasks(tasks)


def register_paired_h0500_campaigns(db: CheckpointDB) -> tuple[int, int]:
    # Paired Exp F (1,000 configs) at historical h=0.500 mm (2ad37a6)
    df_f = pd.read_csv(STAGE2_DIR / "configs" / "exp_f_selected_1000.csv")
    tasks_f = []
    for _, r in df_f.iterrows():
        sid = int(r["sample_id"])
        pred_fem = [[float(r[f"pred_f{k}_dx_m"]), float(r[f"pred_f{k}_dy_m"])] for k in range(1, 5)]
        true_min = [[float(r[f"min{k}_x_m"]), float(r[f"min{k}_y_m"])] for k in range(1, 4)]
        tasks_f.append(
            {
                "experiment_id": "exp_f_forward_1000_h0500",
                "config_id": sid,
                "mesh_mm": 0.500,
                "drive_mode": "in_phase_2ad37a6",
                "model_id": "mlp_51974",
                "payload": {
                    "task_type": "forward_consistency",
                    "fem_displacements_m": pred_fem,
                    "true_minima_m": true_min,
                    "electrode_boundary_mesh_size_mm": 0.50,
                    "outer_mesh_size_mm": 2.0,
                    "mesh_size_min_m": 250.0e-6,
                    "mesh_size_max_m": 2.0e-3,
                    "solver_mode": "direct_splu",
                },
            }
        )
    nf = db.register_tasks(tasks_f)

    # Paired Exp H (1,000 proposed configs) at historical h=0.500 mm (2ad37a6)
    df_h = pd.read_csv(STAGE2_DIR / "configs" / "exp_h_proposed_1000.csv")
    tasks_h = []
    for _, r in df_h.iterrows():
        pid = int(r["proposal_id"])
        fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
        tasks_h.append(
            {
                "experiment_id": "exp_h_acceptance_1000_h0500",
                "config_id": pid,
                "mesh_mm": 0.500,
                "drive_mode": "in_phase_2ad37a6",
                "payload": {
                    "task_type": "fem_eval",
                    "fem_displacements_m": fem,
                    "electrode_boundary_mesh_size_mm": 0.50,
                    "outer_mesh_size_mm": 2.0,
                    "mesh_size_min_m": 250.0e-6,
                    "mesh_size_max_m": 2.0e-3,
                    "solver_mode": "direct_splu",
                },
            }
        )
    nh = db.register_tasks(tasks_h)
    return nf, nh


def export_provenance_results(db: CheckpointDB, sel_df: pd.DataFrame) -> None:
    out_dir = STAGE2_DIR / "results" / "mesh_provenance"
    out_dir.mkdir(parents=True, exist_ok=True)
    sel_map = sel_df.set_index("sample_id")
    items = db.get_completed_results("exp_prov_30")

    rows = []
    for item in items:
        sid = int(item["config_id"])
        mode = str(item["drive_mode"])
        res = item["result"]
        src = sel_map.loc[sid]
        orig_pts = np.array([[float(src[f"min{k}_x_m"]), float(src[f"min{k}_y_m"])] for k in range(1, 4)])
        in_ph = res.get("in_phase", {})
        rec_pts = np.array(in_ph.get("minima_m", []), dtype=float)
        if res.get("status") == "accepted" and rec_pts.shape == (3, 2):
            m = match_minima_optimal(orig_pts, rec_pts)
            mean_um, rms_um, max_um = m["mean_um"], m["rms_um"], m["max_um"]
        else:
            mean_um, rms_um, max_um = np.nan, np.nan, np.nan
        rows.append(
            {
                "sample_id": sid,
                "seed": int(src["seed"]),
                "seed_segment": str(src["seed_segment"]),
                "mesh_setting": mode,
                "h_mm": float(item["mesh_mm"]),
                "node_count": res.get("node_count", 0),
                "triangle_count": res.get("triangle_count", 0),
                "status": res.get("status"),
                "disc_vs_stored_mean_um": mean_um,
                "disc_vs_stored_rms_um": rms_um,
                "disc_vs_stored_max_um": max_um,
            }
        )

    df_p = pd.DataFrame(rows)
    df_p.to_csv(out_dir / "provenance_30_results.csv", index=False)

    if not df_p.empty:
        grp_rows = []
        for (setting, seed_seg), g in df_p.groupby(["mesh_setting", "seed_segment"], sort=True):
            v = g["disc_vs_stored_max_um"].dropna().to_numpy()
            vm = g["disc_vs_stored_mean_um"].dropna().to_numpy()
            grp_rows.append(
                {
                    "mesh_setting": setting,
                    "seed_segment": seed_seg,
                    "n": len(g),
                    "mean_nodes": float(g["node_count"].mean()),
                    "mean_tris": float(g["triangle_count"].mean()),
                    "mean_of_mean_disc_um": float(np.mean(vm)) if vm.size else np.nan,
                    "max_of_max_disc_um": float(np.max(v)) if v.size else np.nan,
                }
            )
        pd.DataFrame(grp_rows).to_csv(STAGE2_DIR / "tables" / "mesh_provenance_by_seed.csv", index=False)
        print("Provenance summary by seed & mesh setting:")
        print(pd.DataFrame(grp_rows).to_string(index=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=STAGE2_DIR / "checkpoints" / "stage02.sqlite")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-paired-campaigns", action="store_true")
    args = parser.parse_args()

    dataset_path = REPO_ROOT / "validation_results" / "generated_dataset_merged_51974" / "synthetic_clean_ml.csv"
    sel_df = select_30_across_seeds(dataset_path)
    sel_df.to_csv(STAGE2_DIR / "configs" / "provenance_audit_30.csv", index=False)

    with CheckpointDB(args.db) as db:
        n30 = register_30_audit_tasks(db, sel_df)
        print(f"Registered exp_prov_30 tasks: {n30}", flush=True)
        if not args.skip_paired_campaigns:
            nf, nh = register_paired_h0500_campaigns(db)
            print(f"Registered paired h=0.500mm tasks: F={nf}, H={nh}", flush=True)

    run_experiment_tasks(
        db_path=args.db,
        progress_path=STAGE2_DIR / "progress.json",
        log_path=STAGE2_DIR / "logs" / "campaign.log",
        experiment_id="exp_prov_30",
        workers=args.workers,
        resume=True,
    )
    with CheckpointDB(args.db) as db:
        export_provenance_results(db, sel_df)

    if not args.skip_paired_campaigns:
        run_experiment_tasks(
            db_path=args.db,
            progress_path=STAGE2_DIR / "progress.json",
            log_path=STAGE2_DIR / "logs" / "campaign.log",
            experiment_id="exp_f_forward_1000_h0500",
            workers=args.workers,
            mesh_mm=0.500,
            resume=True,
        )
        run_experiment_tasks(
            db_path=args.db,
            progress_path=STAGE2_DIR / "progress.json",
            log_path=STAGE2_DIR / "logs" / "campaign.log",
            experiment_id="exp_h_acceptance_1000_h0500",
            workers=args.workers,
            mesh_mm=0.500,
            resume=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
