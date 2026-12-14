"""Stage 3 measurement-noise, common-mode bias, synthetic curvature sensitivity, and physical mode ablation."""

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

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from stage3_common import (  # noqa: E402
    IN_EIG_COLS,
    MICROMETRES_PER_METRE,
    OPP_EIG_COLS,
    OPP_POS_COLS,
    RECALC_IN_COLS,
    STAGE3_DIR,
    W_TARGET_COLS,
    build_stage3_estimator,
    compute_regression_metrics,
    csv_out,
    json_out,
    sort_in_phase_minima,
    w_to_f,
)
from run_ml_experiments import PRIMARY_SEEDS, extract_feature_matrix  # noqa: E402


def build_physical_mode_basis() -> tuple[list[str], np.ndarray]:
    """Exact 8x8 orthonormal physical basis on F-order displacements (F1 UL, F2 UR, F3 LL, F4 LR)."""
    # Electrode nominal unit signs: F1=(-1,+1), F2=(+1,+1), F3=(-1,-1), F4=(+1,-1) / sqrt(2)
    # Orthogonal spatial combinations across [F1, F2, F3, F4]:
    u_shift = np.array([1.0, 1.0, 1.0, 1.0]) / 2.0
    u_lr = np.array([-1.0, 1.0, -1.0, 1.0]) / 2.0      # X-mirror (left=-1, right=+1)
    u_tb = np.array([1.0, 1.0, -1.0, -1.0]) / 2.0      # Y-mirror (top=+1, bottom=-1)
    u_diag = np.array([1.0, -1.0, -1.0, 1.0]) / 2.0    # Alternating diagonal (F1,F4 vs F2,F3)

    # Map onto (F1_dx, F1_dy, F2_dx, F2_dy, F3_dx, F3_dy, F4_dx, F4_dy)
    def _vec(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        out = np.zeros(8, dtype=float)
        out[0::2] = ux
        out[1::2] = uy
        return out

    sqrt2 = np.sqrt(2.0)
    names = [
        "mode1_rigid_shift_x",
        "mode2_rigid_shift_y",
        "mode3_radial_breathing",
        "mode4_xy_aspect_stretch",
        "mode5_rigid_rotation",
        "mode6_diagonal_shear",
        "mode7_alt_diag_x",
        "mode8_alt_diag_y",
    ]
    Q = np.vstack([
        _vec(u_shift, np.zeros(4)),
        _vec(np.zeros(4), u_shift),
        _vec(u_lr / sqrt2, u_tb / sqrt2),     # radial expansion/contraction: right +x, top +y
        _vec(u_lr / sqrt2, -u_tb / sqrt2),    # +x expand, -y contract
        _vec(-u_tb / sqrt2, u_lr / sqrt2),    # CCW rotation
        _vec(u_tb / sqrt2, u_lr / sqrt2),     # shear
        _vec(u_diag, np.zeros(4)),            # alternating diagonal F1/F4 vs F2/F3 dx
        _vec(np.zeros(4), u_diag),            # alternating diagonal F1/F4 vs F2/F3 dy
    ])
    assert np.allclose(Q @ Q.T, np.eye(8), atol=1e-14), "Physical mode basis must be orthonormal!"
    return names, Q


def run_noise_and_bias(
    te_df: pd.DataFrame,
    models_dir: Path,
    dataset_sha: str,
) -> None:
    y_te = te_df[list(W_TARGET_COLS)].to_numpy(dtype=float)
    X_in_clean = te_df[list(RECALC_IN_COLS)].to_numpy(dtype=float)
    X_opp_clean = te_df[list(OPP_POS_COLS)].to_numpy(dtype=float)

    # Load all 5 seeds of MLP-6 and MLP-8
    mlp6_models = {s: joblib.load(models_dir / f"primary__mlp__feat6__n4000__s{s}__default.joblib") for s in PRIMARY_SEEDS}
    mlp8_models = {s: joblib.load(models_dir / f"primary__mlp__feat8__n4000__s{s}__default.joblib") for s in PRIMARY_SEEDS}

    # 1. Gaussian noise (sigma = 0, 5, 10, 25, 50 um; 20 nonzero realizations)
    sigmas_um = [0.0, 5.0, 10.0, 25.0, 50.0]
    rng = np.random.default_rng(159200)
    realization_rows: list[dict[str, Any]] = []
    paired_noise_rows: list[dict[str, Any]] = []

    for sigma in sigmas_um:
        n_reps = 1 if sigma == 0.0 else 20
        sigma_m = sigma * 1.0e-6
        for rep in range(n_reps):
            if sigma == 0.0:
                X6_meas = X_in_clean.copy()
                X8_opp = X_opp_clean.copy()
            else:
                eps_in = rng.normal(0.0, sigma_m, size=X_in_clean.shape)
                eps_opp = rng.normal(0.0, sigma_m, size=X_opp_clean.shape)
                X6_meas = sort_in_phase_minima(X_in_clean + eps_in)
                X8_opp = X_opp_clean + eps_opp
            X8_meas = np.hstack([X6_meas, X8_opp])

            for seed in PRIMARY_SEEDS:
                p6 = np.asarray(mlp6_models[seed].predict(X6_meas), dtype=float)
                p8 = np.asarray(mlp8_models[seed].predict(X8_meas), dtype=float)
                m6 = compute_regression_metrics(y_te, p6)
                m8 = compute_regression_metrics(y_te, p8)
                realization_rows.append({"model_label": "MLP-6", "seed": seed, "sigma_um": sigma, "rep": rep, **m6})
                realization_rows.append({"model_label": "MLP-8", "seed": seed, "sigma_um": sigma, "rep": rep, **m8})
                paired_noise_rows.append({
                    "sigma_um": sigma,
                    "rep": rep,
                    "seed": seed,
                    "mae_6_um": m6["coordinate_mae_um"],
                    "mae_8_um": m8["coordinate_mae_um"],
                    "mae_reduction_um": m6["coordinate_mae_um"] - m8["coordinate_mae_um"],
                    "rel_mae_reduction_pct": 100.0 * (m6["coordinate_mae_um"] - m8["coordinate_mae_um"]) / m6["coordinate_mae_um"],
                    "rmse_reduction_um": m6["coordinate_rmse_um"] - m8["coordinate_rmse_um"],
                    "pos_err_reduction_um": m6["mean_position_error_um"] - m8["mean_position_error_um"],
                })

    noise_df = pd.DataFrame(realization_rows)
    pnoise_df = pd.DataFrame(paired_noise_rows)
    csv_out(STAGE3_DIR / "results" / "noise_robustness" / "gaussian_noise_realizations.csv", noise_df)

    # Summarize across seeds & realizations + paired advantage across sigma
    noise_summary = (
        noise_df.groupby(["model_label", "sigma_um"], as_index=False)
        .agg(
            n_eval=("mae_um" if "mae_um" in noise_df.columns else "coordinate_mae_um", "count"),
            mae_mean_um=("coordinate_mae_um", "mean"),
            mae_sd_um=("coordinate_mae_um", "std"),
            rmse_mean_um=("coordinate_rmse_um", "mean"),
            rmse_sd_um=("coordinate_rmse_um", "std"),
            pos_err_mean_um=("mean_position_error_um", "mean"),
            pos_err_sd_um=("mean_position_error_um", "std"),
        )
    )
    # Add relative degradation vs sigma=0 baseline per model
    base_mae = noise_summary.loc[noise_summary["sigma_um"] == 0.0].set_index("model_label")["mae_mean_um"].to_dict()
    noise_summary["rel_mae_degradation_pct"] = [
        100.0 * (r["mae_mean_um"] - base_mae[r["model_label"]]) / base_mae[r["model_label"]]
        for _, r in noise_summary.iterrows()
    ]
    paired_sum = (
        pnoise_df.groupby("sigma_um", as_index=False)
        .agg(
            mae_diff_mean_um=("mae_reduction_um", "mean"),
            mae_diff_sd_um=("mae_reduction_um", "std"),
            mae_diff_rel_pct=("rel_mae_reduction_pct", "mean"),
            rmse_diff_mean_um=("rmse_reduction_um", "mean"),
            pos_diff_mean_um=("pos_err_reduction_um", "mean"),
        )
    )
    csv_out(STAGE3_DIR / "results" / "noise_robustness" / "gaussian_noise_summary.csv", noise_summary)
    csv_out(STAGE3_DIR / "results" / "noise_robustness" / "gaussian_noise_paired_diff.csv", paired_sum)
    csv_out(STAGE3_DIR / "tables" / "noise_robustness_summary.csv", noise_summary.merge(paired_sum, on="sigma_um", how="left"))

    # 2. Common-mode coordinate bias (b = 10, 25, 50 um x 8 angles, seed 42 + all 5 seeds)
    bias_rows = []
    for b_um in (10.0, 25.0, 50.0):
        b_m = b_um * 1.0e-6
        for ang_deg in (0, 45, 90, 135, 180, 225, 270, 315):
            rad = np.deg2rad(ang_deg)
            shift = np.array([b_m * np.cos(rad), b_m * np.sin(rad)])
            X6_b = sort_in_phase_minima(X_in_clean + np.tile(shift, 3))
            X8_b = np.hstack([X6_b, X_opp_clean + shift])
            for seed in PRIMARY_SEEDS:
                m6 = compute_regression_metrics(y_te, mlp6_models[seed].predict(X6_b))
                m8 = compute_regression_metrics(y_te, mlp8_models[seed].predict(X8_b))
                bias_rows.append({"model_label": "MLP-6", "seed": seed, "bias_um": b_um, "angle_deg": ang_deg, **m6})
                bias_rows.append({"model_label": "MLP-8", "seed": seed, "bias_um": b_um, "angle_deg": ang_deg, **m8})
    bias_df = pd.DataFrame(bias_rows)
    csv_out(STAGE3_DIR / "results" / "noise_robustness" / "common_mode_bias_all.csv", bias_df)
    bias_sum = (
        bias_df.groupby(["model_label", "bias_um"], as_index=False)
        .agg(
            mae_mean_um=("coordinate_mae_um", "mean"),
            mae_min_dir_um=("coordinate_mae_um", "min"),
            mae_max_dir_um=("coordinate_mae_um", "max"),
            rmse_mean_um=("coordinate_rmse_um", "mean"),
            pos_mean_um=("mean_position_error_um", "mean"),
        )
    )
    csv_out(STAGE3_DIR / "tables" / "common_mode_bias_summary.csv", bias_sum)

    # 3. Synthetic relative curvature-uncertainty scenario (Section 21) on MLP-10 and MLP-16 (seed 42)
    mlp10_m = joblib.load(models_dir / "primary__mlp__feat10__n4000__s42__default.joblib")
    mlp16_m = joblib.load(models_dir / "primary__mlp__feat16__n4000__s42__default.joblib")
    X_10_clean = extract_feature_matrix(te_df, "feat10")
    X_16_clean = extract_feature_matrix(te_df, "feat16")
    rng_c = np.random.default_rng(159250)
    curv_rows = []
    for delta_rel in (0.0, 0.01, 0.05, 0.10):
        n_rep = 1 if delta_rel == 0.0 else 20
        for rep in range(n_rep):
            X10_p = X_10_clean.copy()
            X16_p = X_16_clean.copy()
            if delta_rel > 0.0:
                m_opp = np.maximum(1.0 + rng_c.normal(0.0, delta_rel, size=(len(te_df), 2)), 0.1)
                m_in = np.maximum(1.0 + rng_c.normal(0.0, delta_rel, size=(len(te_df), 6)), 0.1)
                X10_p[:, 8:10] *= m_opp
                X16_p[:, 8:14] *= m_in
                X16_p[:, 14:16] *= m_opp
            m10 = compute_regression_metrics(y_te, mlp10_m.predict(X10_p))
            m16 = compute_regression_metrics(y_te, mlp16_m.predict(X16_p))
            curv_rows.append({"scenario": "synthetic_rel_curvature_noise", "model_label": "MLP-10", "delta_rel_pct": delta_rel * 100.0, "rep": rep, **m10})
            curv_rows.append({"scenario": "synthetic_rel_curvature_noise", "model_label": "MLP-16", "delta_rel_pct": delta_rel * 100.0, "rep": rep, **m16})
    curv_df = pd.DataFrame(curv_rows)
    csv_out(STAGE3_DIR / "results" / "noise_robustness" / "synthetic_curvature_noise_realizations.csv", curv_df)
    curv_sum = curv_df.groupby(["scenario", "model_label", "delta_rel_pct"], as_index=False).agg(
        mae_mean_um=("coordinate_mae_um", "mean"),
        mae_sd_um=("coordinate_mae_um", "std"),
        rmse_mean_um=("coordinate_rmse_um", "mean"),
    )
    csv_out(STAGE3_DIR / "tables" / "synthetic_curvature_noise_summary.csv", curv_sum)

    # 4. Combined spatial coordinate + synthetic curvature noise scenario for MLP-10 (seed 42)
    rng_comb = np.random.default_rng(159260)
    comb_rows = []
    for delta_rel in (0.0, 0.01):
        for sigma in sigmas_um:
            n_rep = 1 if (sigma == 0.0 and delta_rel == 0.0) else 20
            sigma_m = sigma * 1.0e-6
            for rep in range(n_rep):
                X_in_p = X_in_clean if sigma == 0.0 else sort_in_phase_minima(X_in_clean + rng_comb.normal(0.0, sigma_m, size=X_in_clean.shape))
                X_opp_p = X_opp_clean if sigma == 0.0 else (X_opp_clean + rng_comb.normal(0.0, sigma_m, size=X_opp_clean.shape))
                eig_p = te_df[list(OPP_EIG_COLS)].to_numpy(dtype=float).copy()
                if delta_rel > 0.0:
                    eig_p *= np.maximum(1.0 + rng_comb.normal(0.0, delta_rel, size=eig_p.shape), 0.1)
                X10_comb = np.hstack([X_in_p, X_opp_p, eig_p])
                m10 = compute_regression_metrics(y_te, mlp10_m.predict(X10_comb))
                comb_rows.append({"scenario": "synthetic_spatial_plus_curvature", "model_label": "MLP-10", "sigma_um": sigma, "delta_rel_pct": delta_rel * 100.0, "rep": rep, **m10})
    comb_df = pd.DataFrame(comb_rows)
    comb_sum = comb_df.groupby(["scenario", "model_label", "sigma_um", "delta_rel_pct"], as_index=False).agg(
        mae_mean_um=("coordinate_mae_um", "mean"),
        mae_sd_um=("coordinate_mae_um", "std"),
        rmse_mean_um=("coordinate_rmse_um", "mean"),
        pos_err_mean_um=("mean_position_error_um", "mean"),
    )
    csv_out(STAGE3_DIR / "results" / "noise_robustness" / "mlp10_combined_noise_summary.csv", comb_sum)
    csv_out(STAGE3_DIR / "tables" / "mlp10_combined_noise_summary.csv", comb_sum)


def run_physical_interpretation_and_ablation(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    models_dir: Path,
) -> None:
    y_tr = tr_df[list(W_TARGET_COLS)].to_numpy(dtype=float)
    y_te = te_df[list(W_TARGET_COLS)].to_numpy(dtype=float)
    y_te_f = w_to_f(y_te)

    # 1. Orthogonal 8D Physical Symmetry-Mode Decomposition
    mode_names, Q = build_physical_mode_basis()
    mode_rows = []
    for lbl, fset in (("MLP-6", "feat6"), ("MLP-8", "feat8"), ("MLP-10", "feat10"), ("MLP-16", "feat16")):
        for seed in PRIMARY_SEEDS:
            est = joblib.load(models_dir / f"primary__mlp__{fset}__n4000__s{seed}__default.joblib")
            pred_f = w_to_f(est.predict(extract_feature_matrix(te_df, fset)))
            err_f_um = MICROMETRES_PER_METRE * (pred_f - y_te_f)
            proj_err = err_f_um @ Q.T
            proj_true = (MICROMETRES_PER_METRE * y_te_f) @ Q.T
            for i, mname in enumerate(mode_names):
                denom = float(np.sum((proj_true[:, i] - proj_true[:, i].mean()) ** 2))
                r2_m = float(1.0 - np.sum(proj_err[:, i] ** 2) / denom)
                mode_rows.append({
                    "model_label": lbl,
                    "seed": seed,
                    "mode": mname,
                    "mode_mae_um": float(np.mean(np.abs(proj_err[:, i]))),
                    "mode_rmse_um": float(np.sqrt(np.mean(proj_err[:, i] ** 2))),
                    "mode_r2": r2_m,
                })
    mode_df = pd.DataFrame(mode_rows)
    mode_agg = (
        mode_df.groupby(["model_label", "mode"], as_index=False)
        .agg(
            mode_mae_mean_um=("mode_mae_um", "mean"),
            mode_mae_sd_um=("mode_mae_um", "std"),
            mode_rmse_mean_um=("mode_rmse_um", "mean"),
            mode_rmse_sd_um=("mode_rmse_um", "std"),
            mode_r2_mean=("mode_r2", "mean"),
        )
    )
    csv_out(STAGE3_DIR / "results" / "ablation" / "physical_mode_decomposition.csv", mode_agg)
    csv_out(STAGE3_DIR / "tables" / "physical_mode_decomposition.csv", mode_agg)

    # 2. Targeted Feature Ablations (seed 42 on exact same cohort)
    ablation_specs: list[tuple[str, list[str]]] = [
        ("OppPosOnly-2", list(OPP_POS_COLS)),
        ("MLP6+OppX-7", list(RECALC_IN_COLS) + ["opp_min_x_m"]),
        ("MLP6+OppY-7", list(RECALC_IN_COLS) + ["opp_min_y_m"]),
        ("MLP8+OppEig1-9", list(RECALC_IN_COLS + OPP_POS_COLS) + ["opp_min_eig1"]),
        ("MLP8+OppEig2-9", list(RECALC_IN_COLS + OPP_POS_COLS) + ["opp_min_eig2"]),
        ("MLP8+InEigsOnly-14", list(RECALC_IN_COLS + OPP_POS_COLS + IN_EIG_COLS)),
        ("MLP10+OppHess3-11", list(RECALC_IN_COLS + OPP_POS_COLS) + ["opp_min_hess_xx", "opp_min_hess_xy", "opp_min_hess_yy"]),
    ]
    abl_rows = []
    for name, cols in ablation_specs:
        est = build_stage3_estimator("mlp", random_state=42)
        est.fit(tr_df[cols].to_numpy(dtype=float), y_tr)
        pred = np.asarray(est.predict(te_df[cols].to_numpy(dtype=float)), dtype=float)
        m = compute_regression_metrics(y_te, pred)
        abl_rows.append({"ablation_model": name, "n_features": len(cols), **m})
    csv_out(STAGE3_DIR / "results" / "ablation" / "feature_ablation_summary.csv", abl_rows)
    csv_out(STAGE3_DIR / "tables" / "feature_ablation_summary.csv", abl_rows)

    # 3. Feature-target Pearson & Spearman correlation summary (on training rows)
    feat_cols = list(RECALC_IN_COLS + OPP_POS_COLS + OPP_EIG_COLS + IN_EIG_COLS)
    tgt_f = w_to_f(y_tr)
    f_cols = [f"f{k}_d{ax}_m" for k in range(1, 5) for ax in ("x", "y")]
    corr_rows = []
    for fc in feat_cols:
        fv = tr_df[fc].to_numpy(dtype=float)
        for ti, tc in enumerate(f_cols):
            tv = tgt_f[:, ti]
            pear = float(np.corrcoef(fv, tv)[0, 1])
            spear = float(spearmanr(fv, tv).statistic)
            corr_rows.append({"feature": fc, "target_f": tc, "pearson_r": pear, "abs_pearson_r": abs(pear), "spearman_rho": spear})
    corr_df = pd.DataFrame(corr_rows)
    csv_out(STAGE3_DIR / "results" / "ablation" / "feature_target_correlations.csv", corr_df)

    # Also summarize opposite-phase feature statistics
    opp_stats = {
        "n_train_valid": int(len(tr_df)),
        "n_test_valid": int(len(te_df)),
        "opp_min_x_um_sd": float(te_df["opp_min_x_m"].std() * 1e6),
        "opp_min_y_um_sd": float(te_df["opp_min_y_m"].std() * 1e6),
        "opp_min_r_um_median": float(np.hypot(te_df["opp_min_x_m"], te_df["opp_min_y_m"]).median() * 1e6),
        "opp_min_eig1_median": float(te_df["opp_min_eig1"].median()),
        "opp_min_eig2_median": float(te_df["opp_min_eig2"].median()),
        "opp_eig_anisotropy_median_pct": float(
            np.median(100.0 * (te_df["opp_min_eig2"] - te_df["opp_min_eig1"]) / te_df["opp_min_eig1"])
        ),
        "opp_x_vs_in_centroid_x_pearson": float(
            np.corrcoef(
                te_df["opp_min_x_m"],
                te_df[["in_min1_x_m", "in_min2_x_m", "in_min3_x_m"]].mean(axis=1),
            )[0, 1]
        ),
        "opp_y_vs_in_centroid_y_pearson": float(
            np.corrcoef(
                te_df["opp_min_y_m"],
                te_df[["in_min1_y_m", "in_min2_y_m", "in_min3_y_m"]].mean(axis=1),
            )[0, 1]
        ),
    }
    json_out(STAGE3_DIR / "results" / "ablation" / "observable_physics_summary.json", opp_stats)

    # 4. Observable redundancy diagnostic: how well can in6 predict opp_pos vs opp_eig?
    from sklearn.metrics import r2_score
    X_in6_tr = tr_df[list(RECALC_IN_COLS)].to_numpy(dtype=float)
    X_in6_te = te_df[list(RECALC_IN_COLS)].to_numpy(dtype=float)
    red_rows = []
    for target_name, cols, unit_scale in (
        ("opp_min_pos_xy", list(OPP_POS_COLS), 1.0e6),
        ("opp_min_eigs", list(OPP_EIG_COLS), 1.0),
    ):
        est_red = build_stage3_estimator("mlp", random_state=42)
        yt_tr = tr_df[cols].to_numpy(dtype=float)
        yt_te = te_df[cols].to_numpy(dtype=float)
        est_red.fit(X_in6_tr, yt_tr)
        yp_te = np.asarray(est_red.predict(X_in6_te), dtype=float)
        r2s = r2_score(yt_te, yp_te, multioutput="raw_values")
        mae_scaled = float(np.mean(np.abs(yp_te - yt_te) * unit_scale))
        red_rows.append({
            "predicted_observable": target_name,
            "mean_r2_from_in6": float(np.mean(r2s)),
            "comp1_r2": float(r2s[0]),
            "comp2_r2": float(r2s[1]),
            "mae_in_native_or_um": mae_scaled,
        })
    csv_out(STAGE3_DIR / "results" / "ablation" / "observable_redundancy_from_in6.csv", red_rows)
    csv_out(STAGE3_DIR / "tables" / "observable_redundancy_from_in6.csv", red_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 noise robustness and physical ablation experiments.")
    parser.add_argument("--dataset", type=Path, default=STAGE3_DIR / "datasets" / "extended_observables_5000.parquet")
    parser.add_argument("--models-dir", type=Path, default=STAGE3_DIR / "checkpoints" / "models")
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.dataset)
    valid_df = df.loc[df["valid_all_features"] == True].copy()  # noqa: E712
    tr_df = valid_df.loc[valid_df["split"] == "train"].sort_values("sample_id").reset_index(drop=True)
    te_df = valid_df.loc[valid_df["split"] == "test"].sort_values("sample_id").reset_index(drop=True)
    manifest = Path(args.dataset).with_name("dataset_manifest.json")
    dataset_sha = ""
    if manifest.exists():
        import json
        dataset_sha = json.loads(manifest.read_text(encoding="utf-8")).get("dataset_parquet_sha256", "")

    run_noise_and_bias(te_df, args.models_dir, dataset_sha)
    run_physical_interpretation_and_ablation(tr_df, te_df, args.models_dir)
    print("Completed Stage 3 noise robustness, bias, curvature sensitivity, and physical mode decomposition.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
