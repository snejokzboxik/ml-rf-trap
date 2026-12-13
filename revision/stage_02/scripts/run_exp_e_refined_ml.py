"""Experiment E: Evaluate existing unmodified MLP across FEM mesh resolutions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent
sys.path.insert(0, str(STAGE2_DIR / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from checkpoint_db import CheckpointDB  # noqa: E402
from rf_trap_forward.dataset import sort_points_by_polar_angle  # noqa: E402
from rf_trap_forward.inverse_training import TARGET_COLUMNS, compute_inverse_metrics  # noqa: E402


def _eval_subset(
    y_true_m: np.ndarray,
    X_min_m: np.ndarray,
    mlp: object,
    pred_orig_m: np.ndarray | None = None,
) -> dict[str, Any]:
    pred_m = mlp.predict(X_min_m)
    m = compute_inverse_metrics(y_true_m, pred_m)
    r2_per_comp = [float(r2_score(y_true_m[:, j], pred_m[:, j])) for j in range(8)]
    out: dict[str, Any] = {
        "n_valid": int(y_true_m.shape[0]),
        "mae_um": m.overall_mae_um,
        "rmse_um": m.overall_rmse_um,
        "max_coord_err_um": m.max_absolute_error_um,
        "mean_2d_vec_err_um": float(np.mean(m.per_electrode_vector_error_mean_um)),
        "max_2d_vec_err_um": float(np.max(m.per_electrode_vector_error_max_um)),
        "mean_r2": float(np.mean(r2_per_comp)),
        "r2_per_component": r2_per_comp,
        "per_output_mae_um": [float(x) for x in m.per_output_mae_um],
    }
    if pred_orig_m is not None:
        shift_um = 1.0e6 * (pred_m - pred_orig_m)
        out["pred_shift_vs_orig_mae_um"] = float(np.mean(np.abs(shift_um)))
        out["pred_shift_vs_orig_rms_um"] = float(np.sqrt(np.mean(np.square(shift_um))))
        out["pred_shift_vs_orig_max_um"] = float(np.max(np.abs(shift_um)))
    return out


def main() -> int:
    db_path = STAGE2_DIR / "checkpoints" / "stage02.sqlite"
    model_path = REPO_ROOT / "validation_results" / "inverse_model_merged_51974" / "mlp.joblib"
    out_dir = STAGE2_DIR / "results" / "refined_input_ml"
    out_dir.mkdir(parents=True, exist_ok=True)

    mlp = joblib.load(model_path)
    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv").set_index("sample_id")
    w_cols = list(TARGET_COLUMNS)
    m_cols = [f"min{k}_{ax}_m" for k in range(1, 4) for ax in ("x", "y")]

    with CheckpointDB(db_path) as db:
        exp_b = db.get_completed_results("exp_b_mesh_conv")
        exp_c = db.get_completed_results("exp_c_fine_mesh")

    # Organize minima by (sid, mesh_mm)
    min_by_mesh: dict[str, dict[int, np.ndarray]] = {
        "orig_0.500mm": {},
        "0.100mm": {},
        "0.050mm": {},
        "0.025mm": {},
        "0.0125mm": {},
    }
    status_by_mesh: dict[str, dict[int, str]] = {k: {} for k in min_by_mesh}

    for sid, r in exp_a.iterrows():
        sid_i = int(sid)
        min_by_mesh["orig_0.500mm"][sid_i] = r[m_cols].to_numpy(dtype=float).reshape(3, 2)
        status_by_mesh["orig_0.500mm"][sid_i] = "accepted"

    for item in exp_b:
        sid_i = int(item["config_id"])
        h_key = f"{float(item['mesh_mm']):.3f}mm"
        res = item["result"]
        status_by_mesh[h_key][sid_i] = str(res.get("status", "unknown"))
        if res.get("status") == "accepted":
            pts = np.array(res["in_phase"]["minima_m"], dtype=float)
            min_by_mesh[h_key][sid_i] = sort_points_by_polar_angle(pts)

    for item in exp_c:
        sid_i = int(item["config_id"])
        res = item["result"]
        status_by_mesh["0.0125mm"][sid_i] = str(res.get("status", "unknown"))
        if res.get("status") == "accepted":
            pts = np.array(res["in_phase"]["minima_m"], dtype=float)
            min_by_mesh["0.0125mm"][sid_i] = sort_points_by_polar_angle(pts)

    # Common valid across primary 4 resolutions (orig, 0.100, 0.050, 0.025)
    all_200_ids = sorted(int(s) for s in exp_a.index)
    common_ids = [
        sid for sid in all_200_ids
        if all(sid in min_by_mesh[k] for k in ("orig_0.500mm", "0.100mm", "0.050mm", "0.025mm"))
    ]
    excluded_ids = [sid for sid in all_200_ids if sid not in common_ids]

    y_common = exp_a.loc[common_ids, w_cols].to_numpy(dtype=float)
    weights_common = exp_a.loc[common_ids, "sample_weight_pop"].to_numpy(dtype=float)
    X_orig_common = np.vstack([min_by_mesh["orig_0.500mm"][s].reshape(1, 6) for s in common_ids])
    pred_orig_common = mlp.predict(X_orig_common)

    summary_rows = []
    per_cfg_rows = []

    for mesh_label in ("orig_0.500mm", "0.100mm", "0.050mm", "0.025mm"):
        # All valid for this mesh
        v_ids = sorted(min_by_mesh[mesh_label].keys())
        y_v = exp_a.loc[v_ids, w_cols].to_numpy(dtype=float)
        X_v = np.vstack([min_by_mesh[mesh_label][s].reshape(1, 6) for s in v_ids])
        X_v_orig = np.vstack([min_by_mesh["orig_0.500mm"][s].reshape(1, 6) for s in v_ids])
        m_all = _eval_subset(y_v, X_v, mlp, mlp.predict(X_v_orig))

        # Paired common valid subset
        X_c = np.vstack([min_by_mesh[mesh_label][s].reshape(1, 6) for s in common_ids])
        pred_c = mlp.predict(X_c)
        m_comm = _eval_subset(y_common, X_c, mlp, pred_orig_common)

        # Population-reweighted MAE & paired test vs orig
        row_mae_c = 1.0e6 * np.mean(np.abs(pred_c - y_common), axis=1)
        row_mae_orig = 1.0e6 * np.mean(np.abs(pred_orig_common - y_common), axis=1)
        pop_mae = float(np.average(row_mae_c, weights=weights_common))
        delta = row_mae_c - row_mae_orig
        if np.allclose(delta, 0.0):
            p_wilcoxon, p_ttest = 1.0, 1.0
        else:
            _, p_wilcoxon = stats.wilcoxon(delta)
            _, p_ttest = stats.ttest_rel(row_mae_c, row_mae_orig)

        summary_rows.append(
            {
                "mesh_resolution": mesh_label,
                "n_valid_all": m_all["n_valid"],
                "n_common_paired": m_comm["n_valid"],
                "mae_um_common": m_comm["mae_um"],
                "mae_um_pop_weighted": pop_mae,
                "rmse_um_common": m_comm["rmse_um"],
                "max_coord_err_um_common": m_comm["max_coord_err_um"],
                "mean_2d_vec_err_um_common": m_comm["mean_2d_vec_err_um"],
                "mean_r2_common": m_comm["mean_r2"],
                "pred_shift_vs_orig_mae_um": m_comm.get("pred_shift_vs_orig_mae_um", 0.0),
                "pred_shift_vs_orig_max_um": m_comm.get("pred_shift_vs_orig_max_um", 0.0),
                "delta_mae_vs_orig_um": float(np.mean(delta)),
                "paired_ttest_p_vs_orig": float(p_ttest),
                "paired_wilcoxon_p_vs_orig": float(p_wilcoxon),
            }
        )

        for idx_s, sid in enumerate(common_ids):
            per_cfg_rows.append(
                {
                    "sample_id": sid,
                    "stratum": str(exp_a.loc[sid, "stratum"]),
                    "mesh_resolution": mesh_label,
                    "row_mae_um": float(row_mae_c[idx_s]),
                    "delta_mae_vs_orig_um": float(delta[idx_s]),
                    "pred_shift_mae_um": float(1.0e6 * np.mean(np.abs(pred_c[idx_s] - pred_orig_common[idx_s]))),
                    "sample_weight_pop": float(weights_common[idx_s]),
                }
            )

    # Also evaluate 10-config Exp C subset across all 5 resolutions
    c_ids = sorted(min_by_mesh["0.0125mm"].keys())
    c_rows = []
    if c_ids:
        y_c10 = exp_a.loc[c_ids, w_cols].to_numpy(dtype=float)
        pred_orig_10 = mlp.predict(np.vstack([min_by_mesh["orig_0.500mm"][s].reshape(1, 6) for s in c_ids]))
        for mlab in ("orig_0.500mm", "0.100mm", "0.050mm", "0.025mm", "0.0125mm"):
            X10 = np.vstack([min_by_mesh[mlab][s].reshape(1, 6) for s in c_ids])
            m10 = _eval_subset(y_c10, X10, mlp, pred_orig_10)
            c_rows.append({"mesh_resolution": mlab, **m10})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "mlp_refined_input_summary.csv", index=False)
    pd.DataFrame(per_cfg_rows).to_csv(out_dir / "mlp_refined_input_per_config.csv", index=False)
    if c_rows:
        pd.DataFrame(c_rows).to_csv(out_dir / "mlp_exp_c_10_summary.csv", index=False)

    (out_dir / "mlp_refined_input_meta.json").write_text(
        json.dumps(
            {
                "common_valid_count": len(common_ids),
                "excluded_ids": excluded_ids,
                "excluded_statuses": {str(s): {k: status_by_mesh[k].get(s) for k in status_by_mesh} for s in excluded_ids},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("Exp E (MLP on refined inputs) summary:")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
