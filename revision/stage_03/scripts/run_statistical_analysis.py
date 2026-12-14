"""Stage 3 statistical validation: 10,000-resample paired bootstrap, component metrics, and separation stratification."""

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

from stage3_common import (  # noqa: E402
    MICROMETRES_PER_METRE,
    STAGE3_DIR,
    W_TARGET_COLS,
    compute_component_metrics,
    compute_regression_metrics,
    config_losses,
    csv_out,
    json_out,
    npz_out,
    paired_bootstrap,
)


def _load_pred(pred_rel: str) -> dict[str, np.ndarray]:
    b = np.load(STAGE3_DIR.parent.parent / pred_rel)
    return {k: b[k] for k in b.files}


def summarize_paired_comparison(
    draws_a: np.ndarray,
    draws_b: np.ndarray,
    point_a: np.ndarray,
    point_b: np.ndarray,
    label_a: str,
    label_b: str,
    scope: str,
) -> dict[str, Any]:
    """Summarize B minus A (positive reduction means A improves upon B)."""
    # draws shape: (R, 3) for [MAE, RMSE, mean_2D_pos_err]
    names = [("mae", 0), ("rmse", 1), ("pos_err", 2)]
    out: dict[str, Any] = {"scope": scope, "model_improved": label_a, "model_baseline": label_b}
    for m_name, idx in names:
        pt_b = float(point_b[idx])
        pt_a = float(point_a[idx])
        abs_diff_pt = pt_b - pt_a
        rel_diff_pt = 100.0 * abs_diff_pt / pt_b if pt_b != 0 else float("nan")

        abs_draws = draws_b[:, idx] - draws_a[:, idx]
        rel_draws = 100.0 * abs_draws / draws_b[:, idx]
        lo, hi = np.quantile(abs_draws, [0.025, 0.975])
        rlo, rhi = np.quantile(rel_draws, [0.025, 0.975])
        out[f"{m_name}_baseline_um"] = pt_b
        out[f"{m_name}_improved_um"] = pt_a
        out[f"{m_name}_abs_reduction_um"] = abs_diff_pt
        out[f"{m_name}_abs_ci95_low_um"] = float(lo)
        out[f"{m_name}_abs_ci95_high_um"] = float(hi)
        out[f"{m_name}_rel_reduction_pct"] = rel_diff_pt
        out[f"{m_name}_rel_ci95_low_pct"] = float(rlo)
        out[f"{m_name}_rel_ci95_high_pct"] = float(rhi)
        out[f"{m_name}_ci95_excludes_zero"] = bool((lo > 0.0) or (hi < 0.0))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 paired bootstrap and component-level statistics.")
    parser.add_argument("--dataset", type=Path, default=STAGE3_DIR / "datasets" / "extended_observables_5000.parquet")
    parser.add_argument("--per-seed-csv", type=Path, default=STAGE3_DIR / "results" / "feature_comparison" / "per_seed_metrics.csv")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--boot-seed", type=int, default=159168)
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.dataset)
    te_df = df.loc[(df["split"] == "test") & (df["valid_all_features"] == True)].sort_values("sample_id").reset_index(drop=True)  # noqa: E712
    per_seed = pd.read_csv(args.per_seed_csv)

    # Index prediction arrays by (model_label, seed)
    preds_by_key: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for row in per_seed.to_dict(orient="records"):
        lbl = str(row["model_label"])
        seed = int(row["seed"])
        preds_by_key[(lbl, seed)] = _load_pred(str(row["pred_path"]))

    # Build canonical evaluation set per model_label: seed 42 AND 5-seed ensemble predictions
    models_seed42: dict[str, np.ndarray] = {}
    models_ens5: dict[str, np.ndarray] = {}
    truth_m = te_df[list(W_TARGET_COLS)].to_numpy(dtype=float)
    sids = te_df["sample_id"].to_numpy(dtype=np.int64)

    for lbl in sorted(per_seed["model_label"].unique()):
        sub = per_seed.loc[per_seed["model_label"] == lbl].sort_values("seed")
        arrs = []
        for row in sub.to_dict(orient="records"):
            d = preds_by_key[(lbl, int(row["seed"]))]
            assert np.array_equal(d["sample_id"], sids), f"Sample ID mismatch in {lbl}"
            assert np.allclose(d["truth_w_m"], truth_m, rtol=0, atol=1e-15), f"Truth mismatch in {lbl}"
            arrs.append(d["prediction_w_m"])
            if int(row["seed"]) == 42:
                models_seed42[lbl] = d["prediction_w_m"]
        if len(arrs) > 1:
            models_ens5[lbl] = np.mean(np.stack(arrs, axis=0), axis=0)
        elif lbl in models_seed42:
            models_ens5[lbl] = models_seed42[lbl]

    # Paired bootstrap over seed 42 models AND 5-seed ensemble predictions
    all_labels_42 = sorted(models_seed42.keys())
    losses_42 = np.stack([config_losses(truth_m, models_seed42[k]) for k in all_labels_42], axis=1)
    draws_42 = paired_bootstrap(losses_42, n_resamples=args.n_boot, seed=args.boot_seed)
    idx_42 = {k: i for i, k in enumerate(all_labels_42)}

    losses_ens = np.stack([config_losses(truth_m, models_ens5[k]) for k in all_labels_42], axis=1)
    draws_ens = paired_bootstrap(losses_ens, n_resamples=args.n_boot, seed=args.boot_seed + 1)

    npz_out(STAGE3_DIR / "results" / "bootstrap" / "bootstrap_draws_seed42.npz", labels=np.asarray(all_labels_42), draws_seed42=draws_42, draws_ens5=draws_ens)

    # Marginal CIs for all models (seed 42 & 5-seed ensemble)
    marg_rows = []
    for scope, d_arr, p_dict in (("seed42", draws_42, models_seed42), ("ens5_pred", draws_ens, models_ens5)):
        for k in all_labels_42:
            i = idx_42[k]
            m = compute_regression_metrics(truth_m, p_dict[k])
            for m_idx, m_key, pt_val in (
                (0, "coordinate_mae_um", m["coordinate_mae_um"]),
                (1, "coordinate_rmse_um", m["coordinate_rmse_um"]),
                (2, "mean_position_error_um", m["mean_position_error_um"]),
            ):
                lo, hi = np.quantile(d_arr[:, i, m_idx], [0.025, 0.975])
                marg_rows.append(
                    {
                        "scope": scope,
                        "model_label": k,
                        "metric": m_key,
                        "point_um": pt_val,
                        "ci95_low_um": float(lo),
                        "ci95_high_um": float(hi),
                    }
                )
    csv_out(STAGE3_DIR / "results" / "bootstrap" / "marginal_bootstrap_ci.csv", marg_rows)

    comparisons = [
        ("MLP-8", "MLP-6"),
        ("MLP-10", "MLP-8"),
        ("MLP-16", "MLP-10"),
        ("MLP-16", "MLP-8"),
        ("MLP-10", "MLP-6"),
        ("MLP-16", "MLP-6"),
        ("MLP-16-log", "MLP-16"),
        ("MLP-16-log", "MLP-8"),
        ("MLP-6-hist-500", "MLP-6"),
        ("MLP-6-orig-full-h0100", "MLP-6"),
        ("MLP-6-orig-full-h0500", "MLP-6-hist-500"),
        ("Ridge-8", "Ridge-6"),
        ("Ridge-10", "Ridge-8"),
        ("RF-8", "RF-6"),
        ("RF-10", "RF-8"),
        ("MLP-opt-8", "MLP-opt-6"),
    ]
    comp_rows = []
    for a, b in comparisons:
        if a not in idx_42 or b not in idx_42:
            continue
        ia, ib = idx_42[a], idx_42[b]
        pt_a42 = np.array([losses_42[:, ia, 0].mean(), np.sqrt(losses_42[:, ia, 1].mean()), losses_42[:, ia, 2].mean()])
        pt_b42 = np.array([losses_42[:, ib, 0].mean(), np.sqrt(losses_42[:, ib, 1].mean()), losses_42[:, ib, 2].mean()])
        comp_rows.append(summarize_paired_comparison(draws_42[:, ia, :], draws_42[:, ib, :], pt_a42, pt_b42, a, b, "seed42"))

        pt_ae = np.array([losses_ens[:, ia, 0].mean(), np.sqrt(losses_ens[:, ia, 1].mean()), losses_ens[:, ia, 2].mean()])
        pt_be = np.array([losses_ens[:, ib, 0].mean(), np.sqrt(losses_ens[:, ib, 1].mean()), losses_ens[:, ib, 2].mean()])
        comp_rows.append(summarize_paired_comparison(draws_ens[:, ia, :], draws_ens[:, ib, :], pt_ae, pt_be, a, b, "ens5_pred"))

    # Seed-wise paired differences across the 5 seeds
    primary_mlp_seeds = sorted(per_seed.loc[per_seed["model_label"] == "MLP-6", "seed"].unique())
    seed_pair_rows = []
    for a, b in (("MLP-8", "MLP-6"), ("MLP-10", "MLP-8"), ("MLP-16", "MLP-10"), ("MLP-16", "MLP-8"), ("RF-8", "RF-6")):
        diffs_mae = []
        diffs_rmse = []
        diffs_pos = []
        for s in primary_mlp_seeds:
            if (a, s) not in preds_by_key or (b, s) not in preds_by_key:
                continue
            ma = compute_regression_metrics(truth_m, preds_by_key[(a, s)]["prediction_w_m"])
            mb = compute_regression_metrics(truth_m, preds_by_key[(b, s)]["prediction_w_m"])
            diffs_mae.append(mb["coordinate_mae_um"] - ma["coordinate_mae_um"])
            diffs_rmse.append(mb["coordinate_rmse_um"] - ma["coordinate_rmse_um"])
            diffs_pos.append(mb["mean_position_error_um"] - ma["mean_position_error_um"])
        if diffs_mae:
            seed_pair_rows.append(
                {
                    "model_improved": a,
                    "model_baseline": b,
                    "n_seeds": len(diffs_mae),
                    "mae_reduction_mean_um": float(np.mean(diffs_mae)),
                    "mae_reduction_sd_um": float(np.std(diffs_mae, ddof=1)),
                    "mae_reduction_min_um": float(np.min(diffs_mae)),
                    "mae_reduction_max_um": float(np.max(diffs_mae)),
                    "rmse_reduction_mean_um": float(np.mean(diffs_rmse)),
                    "rmse_reduction_sd_um": float(np.std(diffs_rmse, ddof=1)),
                    "pos_reduction_mean_um": float(np.mean(diffs_pos)),
                    "all_seeds_improved_mae": bool(all(d > 0 for d in diffs_mae)),
                }
            )

    csv_out(STAGE3_DIR / "results" / "bootstrap" / "paired_bootstrap_comparisons.csv", comp_rows)
    csv_out(STAGE3_DIR / "tables" / "paired_bootstrap_comparisons.csv", comp_rows)
    csv_out(STAGE3_DIR / "results" / "bootstrap" / "paired_seed_variability.csv", seed_pair_rows)

    # Component-wise metrics (F & W conventions) for main models (5-seed averaged + seed42)
    comp_metric_rows = []
    for lbl in all_labels_42:
        comp_metric_rows.extend(compute_component_metrics(truth_m, models_seed42[lbl], f"{lbl}_seed42"))
        # Average per-seed component metrics for multi-seed models
        sub_seeds = sorted(per_seed.loc[per_seed["model_label"] == lbl, "seed"].unique())
        if len(sub_seeds) > 1:
            per_s = []
            for s in sub_seeds:
                per_s.extend(compute_component_metrics(truth_m, preds_by_key[(lbl, int(s))]["prediction_w_m"], lbl))
            ps_df = pd.DataFrame(per_s)
            grp = (
                ps_df.groupby(["model", "convention", "component"], as_index=False)
                .agg(
                    mae_um=("mae_um", "mean"),
                    rmse_um=("rmse_um", "mean"),
                    r2=("r2", "mean"),
                    mean_signed_residual_um=("mean_signed_residual_um", "mean"),
                    residual_sd_um=("residual_sd_um", "mean"),
                    median_ae_um=("median_ae_um", "mean"),
                    p95_ae_um=("p95_ae_um", "mean"),
                    max_ae_um=("max_ae_um", "mean"),
                )
            )
            grp["model"] = f"{lbl}_mean5"
            comp_metric_rows.extend(grp.to_dict(orient="records"))

    cm_df = pd.DataFrame(comp_metric_rows)
    csv_out(STAGE3_DIR / "results" / "component_metrics" / "component_metrics_f_and_w.csv", cm_df)
    f_summary = cm_df.loc[(cm_df["convention"] == "F") & (~cm_df["model"].str.endswith("_seed42")) | ((cm_df["convention"] == "F") & cm_df["model"].str.startswith("Ridge")) | ((cm_df["convention"] == "F") & cm_df["model"].str.startswith("MLP-6-orig"))]
    csv_out(STAGE3_DIR / "tables" / "component_r2_summary.csv", f_summary)

    # Minimum separation stratified errors
    sep_mm = te_df["in_min_pairwise_distance_m"].to_numpy(dtype=float) * 1.0e3
    bins = [(0.0, 1.5, "<1.50mm"), (1.5, 2.5, "1.50-2.50mm"), (2.5, 4.0, "2.50-4.00mm"), (4.0, 5.5, "4.00-5.50mm"), (5.5, 100.0, ">=5.50mm")]
    sep_rows = []
    for lbl in ("MLP-6", "MLP-8", "MLP-10", "MLP-16", "MLP-16-log", "MLP-6-hist-500"):
        if lbl not in models_seed42:
            continue
        p = models_seed42[lbl]
        for lo_b, hi_b, b_name in bins:
            mask = (sep_mm >= lo_b) & (sep_mm < hi_b)
            if not np.any(mask):
                continue
            m_b = compute_regression_metrics(truth_m[mask], p[mask])
            sep_rows.append({"model_label": lbl, "stratum": b_name, "n_configs": int(np.sum(mask)), **m_b})
    csv_out(STAGE3_DIR / "results" / "component_metrics" / "separation_stratified_errors.csv", sep_rows)
    csv_out(STAGE3_DIR / "tables" / "separation_stratified_errors.csv", sep_rows)

    print("Completed Stage 3 statistical bootstrap, component metrics, and separation stratification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
