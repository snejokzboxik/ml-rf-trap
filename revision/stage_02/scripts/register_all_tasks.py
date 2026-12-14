"""Register deterministic Stage 2 tasks into the SQLite checkpoint database."""

from __future__ import annotations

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


STAGE2_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB = STAGE2_DIR / "checkpoints" / "stage02.sqlite"


def register_exp_b(db: CheckpointDB) -> int:
    df = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv")
    tasks: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        sid = int(r["sample_id"])
        fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
        for h_mm, smode in [(0.100, "auto"), (0.050, "auto"), (0.025, "amg_cg")]:
            tasks.append(
                {
                    "experiment_id": "exp_b_mesh_conv",
                    "config_id": sid,
                    "mesh_mm": h_mm,
                    "drive_mode": "in_phase",
                    "payload": {
                        "task_type": "fem_eval",
                        "fem_displacements_m": fem,
                        "solver_mode": smode,
                        "compute_in_phase": True,
                        "compute_opposite_phase": False,
                        "extract_hessians": False,
                    },
                }
            )
    return db.register_tasks(tasks)


def register_exp_f(db: CheckpointDB) -> int:
    df = pd.read_csv(STAGE2_DIR / "configs" / "exp_f_selected_1000.csv")
    tasks: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        sid = int(r["sample_id"])
        pred_fem = [[float(r[f"pred_f{k}_dx_m"]), float(r[f"pred_f{k}_dy_m"])] for k in range(1, 5)]
        true_min = [[float(r[f"min{k}_x_m"]), float(r[f"min{k}_y_m"])] for k in range(1, 4)]
        tasks.append(
            {
                "experiment_id": "exp_f_forward_1000",
                "config_id": sid,
                "mesh_mm": 0.100,
                "drive_mode": "in_phase",
                "model_id": "mlp_51974",
                "payload": {
                    "task_type": "forward_consistency",
                    "fem_displacements_m": pred_fem,
                    "true_minima_m": true_min,
                    "solver_mode": "auto",
                },
            }
        )
    return db.register_tasks(tasks)


def register_exp_h(db: CheckpointDB) -> int:
    df = pd.read_csv(STAGE2_DIR / "configs" / "exp_h_proposed_1000.csv")
    tasks: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        pid = int(r["proposal_id"])
        fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
        tasks.append(
            {
                "experiment_id": "exp_h_acceptance_1000",
                "config_id": pid,
                "mesh_mm": 0.100,
                "drive_mode": "in_phase",
                "payload": {
                    "task_type": "fem_eval",
                    "fem_displacements_m": fem,
                    "solver_mode": "auto",
                    "compute_in_phase": True,
                    "compute_opposite_phase": False,
                },
            }
        )
    return db.register_tasks(tasks)


def register_exp_g(db: CheckpointDB) -> int:
    base_df = pd.read_csv(STAGE2_DIR / "configs" / "exp_g_selected_100.csv")
    true_map = {
        int(r["sample_id"]): [[float(r[f"min{k}_x_m"]), float(r[f"min{k}_y_m"])] for k in range(1, 4)]
        for _, r in base_df.iterrows()
    }

    noise_df = pd.read_csv(STAGE2_DIR / "configs" / "exp_g_noise_realizations.csv")
    tasks: list[dict[str, Any]] = []
    for _, r in noise_df.iterrows():
        sid = int(r["sample_id"])
        sig = float(r["sigma_um"])
        rep = int(r["rep"])
        pred_fem = [[float(r[f"pred_f{k}_dx_m"]), float(r[f"pred_f{k}_dy_m"])] for k in range(1, 5)]
        noisy_min = [[float(r[f"noisy_min{k}_x_m"]), float(r[f"noisy_min{k}_y_m"])] for k in range(1, 4)]
        tasks.append(
            {
                "experiment_id": "exp_g_noise",
                "config_id": sid,
                "mesh_mm": 0.100,
                "drive_mode": "in_phase",
                "noise_sigma_um": sig,
                "noise_rep": rep,
                "model_id": "mlp_51974",
                "payload": {
                    "task_type": "forward_consistency",
                    "fem_displacements_m": pred_fem,
                    "true_minima_m": true_map[sid],
                    "noisy_minima_m": noisy_min,
                    "solver_mode": "auto",
                },
            }
        )
    n1 = db.register_tasks(tasks)

    bias_df = pd.read_csv(STAGE2_DIR / "configs" / "exp_g_common_mode_bias.csv")
    btasks: list[dict[str, Any]] = []
    for _, r in bias_df.iterrows():
        sid = int(r["sample_id"])
        bx = float(r["bias_x_um"])
        pred_fem = [[float(r[f"pred_f{k}_dx_m"]), float(r[f"pred_f{k}_dy_m"])] for k in range(1, 5)]
        noisy_min = [[float(r[f"noisy_min{k}_x_m"]), float(r[f"noisy_min{k}_y_m"])] for k in range(1, 4)]
        btasks.append(
            {
                "experiment_id": "exp_g_bias",
                "config_id": sid,
                "mesh_mm": 0.100,
                "drive_mode": "in_phase",
                "noise_sigma_um": bx,
                "noise_rep": 0,
                "model_id": "mlp_51974",
                "payload": {
                    "task_type": "forward_consistency",
                    "fem_displacements_m": pred_fem,
                    "true_minima_m": true_map[sid],
                    "noisy_minima_m": noisy_min,
                    "solver_mode": "auto",
                },
            }
        )
    n2 = db.register_tasks(btasks)
    return n1 + n2


def register_exp_i(db: CheckpointDB) -> int:
    df = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv")
    tasks: list[dict[str, Any]] = []
    # Full 200 at h=0.100 mm with factorization reuse (in_phase + opposite_phase + Hessians)
    for _, r in df.iterrows():
        sid = int(r["sample_id"])
        fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
        tasks.append(
            {
                "experiment_id": "exp_i_observables",
                "config_id": sid,
                "mesh_mm": 0.100,
                "drive_mode": "both_reused",
                "payload": {
                    "task_type": "fem_eval",
                    "fem_displacements_m": fem,
                    "solver_mode": "direct_splu",
                    "compute_in_phase": True,
                    "compute_opposite_phase": True,
                    "extract_hessians": True,
                },
            }
        )
    # 50 stratified configs (10 per stratum) at h=0.050 mm for opposite-phase mesh convergence
    for stratum, grp in df.groupby("stratum", sort=False):
        for _, r in grp.iloc[:10].iterrows():
            sid = int(r["sample_id"])
            fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
            tasks.append(
                {
                    "experiment_id": "exp_i_observables",
                    "config_id": sid,
                    "mesh_mm": 0.050,
                    "drive_mode": "opposite_phase",
                    "payload": {
                        "task_type": "fem_eval",
                        "fem_displacements_m": fem,
                        "solver_mode": "direct_splu",
                        "compute_in_phase": False,
                        "compute_opposite_phase": True,
                        "extract_hessians": True,
                    },
                }
            )
    return db.register_tasks(tasks)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--only", type=str, default="all")
    args = parser.parse_args()

    with CheckpointDB(args.db) as db:
        if args.only in ("all", "exp_b"):
            print("Registered exp_b_mesh_conv:", register_exp_b(db))
        if args.only in ("all", "exp_f"):
            print("Registered exp_f_forward_1000:", register_exp_f(db))
        if args.only in ("all", "exp_h"):
            print("Registered exp_h_acceptance_1000:", register_exp_h(db))
        if args.only in ("all", "exp_g"):
            print("Registered exp_g_noise+bias:", register_exp_g(db))
        if args.only in ("all", "exp_i"):
            print("Registered exp_i_observables:", register_exp_i(db))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
