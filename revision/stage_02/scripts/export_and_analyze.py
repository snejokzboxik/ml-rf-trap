"""Aggregate, analyze, compute CIs, export Parquet/CSV datasets, tables, and supplementary snapshots."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent
sys.path.insert(0, str(STAGE2_DIR / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from checkpoint_db import CheckpointDB  # noqa: E402
from fem_core import evaluate_fem_configuration, match_minima_optimal  # noqa: E402
from rf_trap_forward.dataset import sort_points_by_polar_angle  # noqa: E402


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= np.sum(w)
    return float(np.interp(q, cw, v))


def summarize_array(arr: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    if arr.size == 0:
        return {k: float("nan") for k in ("mean", "median", "rms", "std", "p90", "p95", "p99", "max")}
    if weights is None:
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "rms": float(np.sqrt(np.mean(np.square(arr)))),
            "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "p90": float(np.percentile(arr, 90.0)),
            "p95": float(np.percentile(arr, 95.0)),
            "p99": float(np.percentile(arr, 99.0)),
            "max": float(np.max(arr)),
        }
    w = weights / np.sum(weights)
    mean_v = float(np.sum(w * arr))
    var_v = float(np.sum(w * np.square(arr - mean_v)))
    return {
        "mean": mean_v,
        "median": weighted_quantile(arr, w, 0.50),
        "rms": float(np.sqrt(np.sum(w * np.square(arr)))),
        "std": math.sqrt(max(0.0, var_v)),
        "p90": weighted_quantile(arr, w, 0.90),
        "p95": weighted_quantile(arr, w, 0.95),
        "p99": weighted_quantile(arr, w, 0.99),
        "max": float(np.max(arr)),
    }


def bootstrap_config_cis(
    per_cfg_3errs: list[list[float]],
    n_boot: int = 5000,
    seed: int = 20260401,
) -> dict[str, tuple[float, float]]:
    """Configuration-level bootstrap 95% CIs (resampling configs, not individual points)."""
    if not per_cfg_3errs:
        return {}
    mat = np.asarray(per_cfg_3errs, dtype=float)  # (N_cfg, 3)
    n = mat.shape[0]
    rng = np.random.default_rng(seed)
    stats_boot: dict[str, list[float]] = {k: [] for k in ("mean", "median", "rms", "p90", "p95", "p99", "max")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = mat[idx].ravel()
        stats_boot["mean"].append(float(np.mean(sample)))
        stats_boot["median"].append(float(np.median(sample)))
        stats_boot["rms"].append(float(np.sqrt(np.mean(np.square(sample)))))
        stats_boot["p90"].append(float(np.percentile(sample, 90.0)))
        stats_boot["p95"].append(float(np.percentile(sample, 95.0)))
        stats_boot["p99"].append(float(np.percentile(sample, 99.0)))
        stats_boot["max"].append(float(np.max(sample)))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats_boot.items()}


def export_exp_b_and_c(db: CheckpointDB) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv").set_index("sample_id")
    b_items = db.get_completed_results("exp_b_mesh_conv")
    by_cfg: dict[int, dict[float, dict[str, Any]]] = {}
    for item in b_items:
        by_cfg.setdefault(int(item["config_id"]), {})[round(float(item["mesh_mm"]), 4)] = item["result"]

    rows = []
    for sid, r_src in exp_a.iterrows():
        sid_i = int(sid)
        mp = by_cfg.get(sid_i, {})
        row: dict[str, Any] = {
            "sample_id": sid_i,
            "stratum": str(r_src["stratum"]),
            "sample_weight_pop": float(r_src["sample_weight_pop"]),
            "disp_l2_norm_um": float(r_src["disp_l2_norm_um"]),
            "orig_min_pairwise_dist_mm": float(r_src["min_pairwise_distance_mm"]),
        }
        orig_pts = np.array([[float(r_src[f"min{k}_x_m"]), float(r_src[f"min{k}_y_m"])] for k in range(1, 4)])
        for h, hlab in [(0.100, "h100"), (0.050, "h050"), (0.025, "h025")]:
            res = mp.get(h, {})
            in_ph = res.get("in_phase", {})
            row[f"{hlab}_status"] = res.get("status", "missing")
            row[f"{hlab}_nodes"] = res.get("node_count", 0)
            row[f"{hlab}_tris"] = res.get("triangle_count", 0)
            row[f"{hlab}_t_total_s"] = res.get("t_total_s", np.nan)
            row[f"{hlab}_t_mesh_s"] = res.get("t_mesh_s", np.nan)
            row[f"{hlab}_t_solve_s"] = res.get("t_solve_s", np.nan)
            row[f"{hlab}_t_minima_s"] = res.get("t_minima_s", np.nan)
            row[f"{hlab}_rel_res"] = in_ph.get("relative_free_residual", np.nan)
            d_m = in_ph.get("min_pairwise_distance_m")
            row[f"{hlab}_min_sep_mm"] = 1000.0 * float(d_m) if d_m is not None else np.nan
            pts = np.array(in_ph.get("minima_m", []), dtype=float)
            for k in range(1, 4):
                row[f"{hlab}_min{k}_x_m"] = float(pts[k - 1, 0]) if pts.shape == (3, 2) else np.nan
                row[f"{hlab}_min{k}_y_m"] = float(pts[k - 1, 1]) if pts.shape == (3, 2) else np.nan

        if all(mp.get(h, {}).get("status") == "accepted" for h in (0.100, 0.050, 0.025)):
            m100 = np.array(mp[0.100]["in_phase"]["minima_m"])
            m050 = np.array(mp[0.050]["in_phase"]["minima_m"])
            m025 = np.array(mp[0.025]["in_phase"]["minima_m"])
            for tag, pa, pb in [
                ("100_050", m100, m050),
                ("050_025", m050, m025),
                ("100_025", m100, m025),
                ("orig_100", orig_pts, m100),
            ]:
                mm = match_minima_optimal(pa, pb)
                row[f"disc_{tag}_mean_um"] = mm["mean_um"]
                row[f"disc_{tag}_rms_um"] = mm["rms_um"]
                row[f"disc_{tag}_max_um"] = mm["max_um"]
                row[f"disc_{tag}_d1_um"] = mm["distances_um"][0]
                row[f"disc_{tag}_d2_um"] = mm["distances_um"][1]
                row[f"disc_{tag}_d3_um"] = mm["distances_um"][2]
            row["delta_sep_100_050_um"] = 1000.0 * (row["h050_min_sep_mm"] - row["h100_min_sep_mm"])
            row["delta_sep_050_025_um"] = 1000.0 * (row["h025_min_sep_mm"] - row["h050_min_sep_mm"])
        rows.append(row)

    df_b = pd.DataFrame(rows)
    out_b = STAGE2_DIR / "results" / "mesh_convergence"
    out_b.mkdir(parents=True, exist_ok=True)
    df_b.to_parquet(out_b / "mesh_convergence_200.parquet", index=False)
    df_b.to_csv(out_b / "mesh_convergence_200.csv", index=False)

    # Summary tables (unweighted + population-reweighted)
    sum_rows = []
    w_arr = df_b["sample_weight_pop"].to_numpy(dtype=float)
    for pair in ("100_050", "050_025", "100_025", "orig_100"):
        for metric in ("mean_um", "rms_um", "max_um"):
            vals = df_b[f"disc_{pair}_{metric}"].dropna().to_numpy(dtype=float)
            s_unw = summarize_array(vals)
            s_w = summarize_array(vals, w_arr)
            sum_rows.append({"comparison": pair, "per_config_metric": metric, "weighting": "unweighted_stratified_200", "n": len(vals), **s_unw})
            sum_rows.append({"comparison": pair, "per_config_metric": metric, "weighting": "population_reweighted", "n": len(vals), **s_w})
    pd.DataFrame(sum_rows).to_csv(STAGE2_DIR / "tables" / "mesh_convergence_summary.csv", index=False)

    strat_rows = []
    for stratum, grp in df_b.groupby("stratum", sort=False):
        for pair in ("100_050", "050_025", "100_025"):
            s = summarize_array(grp[f"disc_{pair}_mean_um"].dropna().to_numpy(dtype=float))
            strat_rows.append({"stratum": stratum, "comparison": pair, "n": len(grp), **s})
    pd.DataFrame(strat_rows).to_csv(STAGE2_DIR / "tables" / "mesh_convergence_by_stratum.csv", index=False)

    # Exp C (10 configs at h=0.0125 mm)
    c_sel = pd.read_csv(STAGE2_DIR / "configs" / "exp_c_selected_10.csv").set_index("sample_id")
    c_items = db.get_completed_results("exp_c_fine_mesh")
    c_rows = []
    for item in c_items:
        sid = int(item["config_id"])
        res125 = item["result"]
        mp = by_cfg[sid]
        r_b = df_b[df_b["sample_id"] == sid].iloc[0]
        row_c: dict[str, Any] = {
            "sample_id": sid,
            "stratum": str(c_sel.loc[sid, "stratum"]),
            "selection_criterion": str(c_sel.loc[sid, "selection_criterion"]),
            "min_sep_mm": float(r_b["h025_min_sep_mm"]),
            "h0125_status": res125.get("status"),
            "h0125_nodes": res125.get("node_count", 0),
            "h0125_tris": res125.get("triangle_count", 0),
            "h0125_t_total_s": res125.get("t_total_s", np.nan),
            "h0125_rel_res": res125.get("in_phase", {}).get("relative_free_residual", np.nan),
            "disc_100_050_mean_um": float(r_b["disc_100_050_mean_um"]),
            "disc_050_025_mean_um": float(r_b["disc_050_025_mean_um"]),
            "disc_100_025_mean_um": float(r_b["disc_100_025_mean_um"]),
        }
        if res125.get("status") == "accepted":
            m100 = np.array(mp[0.100]["in_phase"]["minima_m"])
            m050 = np.array(mp[0.050]["in_phase"]["minima_m"])
            m025 = np.array(mp[0.025]["in_phase"]["minima_m"])
            m0125 = np.array(res125["in_phase"]["minima_m"])
            row_c["disc_025_0125_mean_um"] = match_minima_optimal(m025, m0125)["mean_um"]
            row_c["disc_025_0125_max_um"] = match_minima_optimal(m025, m0125)["max_um"]
            row_c["disc_050_0125_mean_um"] = match_minima_optimal(m050, m0125)["mean_um"]
            row_c["disc_100_0125_mean_um"] = match_minima_optimal(m100, m0125)["mean_um"]
        c_rows.append(row_c)
    df_c = pd.DataFrame(c_rows)
    out_c = STAGE2_DIR / "results" / "fine_mesh_validation"
    out_c.mkdir(parents=True, exist_ok=True)
    df_c.to_parquet(out_c / "fine_mesh_10.parquet", index=False)
    df_c.to_csv(out_c / "fine_mesh_10.csv", index=False)

    if len(df_c):
        c_sum = []
        for col in ("disc_100_050_mean_um", "disc_050_025_mean_um", "disc_025_0125_mean_um", "disc_100_0125_mean_um"):
            if col in df_c:
                c_sum.append({"metric": col, "n": int(df_c[col].notna().sum()), **summarize_array(df_c[col].dropna().to_numpy())})
        pd.DataFrame(c_sum).to_csv(STAGE2_DIR / "tables" / "fine_mesh_validation_summary.csv", index=False)
    return df_b, df_c


def export_exp_f(db: CheckpointDB) -> pd.DataFrame:
    src = pd.read_csv(STAGE2_DIR / "configs" / "exp_f_selected_1000.csv").set_index("sample_id")
    items = db.get_completed_results("exp_f_forward_1000")
    rows = []
    per_cfg_3errs = []
    for item in items:
        sid = int(item["config_id"])
        res = item["result"]
        r_src = src.loc[sid]
        in_ph = res.get("in_phase", {})
        match = res.get("match_vs_true", {})
        true_w = np.array([[float(r_src[f"w{k}_dx_m"]), float(r_src[f"w{k}_dy_m"])] for k in range(1, 5)])
        pred_w = np.array([[float(r_src[f"pred_w{k}_dx_m"]), float(r_src[f"pred_w{k}_dy_m"])] for k in range(1, 5)])
        geom_mae_um = float(1.0e6 * np.mean(np.abs(pred_w - true_w)))
        geom_rmse_um = float(1.0e6 * np.sqrt(np.mean(np.square(pred_w - true_w))))
        pred_max_abs_um = float(1.0e6 * np.max(np.abs(pred_w)))
        out_of_range = int(np.count_nonzero(np.abs(pred_w) > 500.0e-6))

        dists = match.get("distances_um", [])
        if len(dists) == 3 and res.get("status") == "accepted":
            per_cfg_3errs.append(dists)
        rows.append(
            {
                "sample_id": sid,
                "status": res.get("status"),
                "solver_status": res.get("solver_status"),
                "rejection_reason": res.get("rejection_reason", ""),
                "n_accepted_minima": in_ph.get("accepted_candidate_count", 0),
                "orig_min_sep_mm": float(r_src["min_pairwise_distance_mm"]),
                "recomp_min_sep_mm": 1000.0 * float(in_ph["min_pairwise_distance_m"]) if in_ph.get("min_pairwise_distance_m") else np.nan,
                "geom_mae_um": geom_mae_um,
                "geom_rmse_um": geom_rmse_um,
                "pred_max_abs_um": pred_max_abs_um,
                "out_of_range_coords": out_of_range,
                "fwd_mean_err_um": match.get("mean_um", np.nan),
                "fwd_median_err_um": match.get("median_um", np.nan),
                "fwd_rms_err_um": match.get("rms_um", np.nan),
                "fwd_max_err_um": match.get("max_um", np.nan),
                "t_total_s": res.get("t_total_s", np.nan),
            }
        )
    df_f = pd.DataFrame(rows)
    out_f = STAGE2_DIR / "results" / "forward_consistency"
    out_f.mkdir(parents=True, exist_ok=True)
    df_f.to_parquet(out_f / "forward_consistency_1000.parquet", index=False)
    df_f.to_csv(out_f / "forward_consistency_1000.csv", index=False)

    if per_cfg_3errs:
        flat_errs = np.asarray(per_cfg_3errs, dtype=float).ravel()
        stats_f = summarize_array(flat_errs)
        cis = bootstrap_config_cis(per_cfg_3errs)
        n_tot = len(df_f)
        n_acc = int((df_f["status"] == "accepted").sum())
        sum_rows = []
        for k, val in stats_f.items():
            ci_lo, ci_hi = cis.get(k, (np.nan, np.nan))
            sum_rows.append(
                {
                    "metric": k,
                    "value_um": val,
                    "ci95_low_um": ci_lo,
                    "ci95_high_um": ci_hi,
                    "n_attempted": n_tot,
                    "n_accepted": n_acc,
                    "acceptance_rate": n_acc / max(1, n_tot),
                }
            )
        pd.DataFrame(sum_rows).to_csv(STAGE2_DIR / "tables" / "forward_consistency_summary.csv", index=False)
    return df_f


def export_exp_h(db: CheckpointDB) -> pd.DataFrame:
    items = db.get_completed_results("exp_h_acceptance_1000")
    rows = []
    for item in items:
        res = item["result"]
        in_ph = res.get("in_phase", {})
        rows.append(
            {
                "proposal_id": int(item["config_id"]),
                "status": res.get("status"),
                "solver_status": res.get("solver_status"),
                "rejection_reason": res.get("rejection_reason", ""),
                "n_accepted_minima": in_ph.get("accepted_candidate_count", 0),
                "min_pairwise_distance_mm": 1000.0 * float(in_ph["min_pairwise_distance_m"]) if in_ph.get("min_pairwise_distance_m") else np.nan,
                "node_count": res.get("node_count", 0),
                "t_total_s": res.get("t_total_s", np.nan),
            }
        )
    df_h = pd.DataFrame(rows)
    out_h = STAGE2_DIR / "results" / "acceptance_rate"
    out_h.mkdir(parents=True, exist_ok=True)
    df_h.to_parquet(out_h / "acceptance_rate_1000.parquet", index=False)
    df_h.to_csv(out_h / "acceptance_rate_1000.csv", index=False)

    n = len(df_h)
    if n:
        counts = df_h["status"].value_counts().to_dict()
        cats = ["accepted", "ambiguous_branch", "fewer_than_three_minima", "more_than_three_minima", "geometry_overlap", "solver_failed"]
        for k in counts:
            if k not in cats:
                cats.append(k)
        s_rows = []
        for cat in cats:
            k = int(counts.get(cat, 0))
            w_lo, w_hi = wilson_ci(k, n)
            cp_lo, cp_hi = clopper_pearson_ci(k, n)
            s_rows.append(
                {
                    "category": cat,
                    "count": k,
                    "total": n,
                    "rate": k / n,
                    "pct": 100.0 * k / n,
                    "wilson_ci95_low_pct": 100.0 * w_lo,
                    "wilson_ci95_high_pct": 100.0 * w_hi,
                    "cp_ci95_low_pct": 100.0 * cp_lo,
                    "cp_ci95_high_pct": 100.0 * cp_hi,
                }
            )
        pd.DataFrame(s_rows).to_csv(STAGE2_DIR / "tables" / "acceptance_rate_summary.csv", index=False)
    return df_h


def export_exp_g(db: CheckpointDB, df_f: pd.DataFrame) -> pd.DataFrame:
    base100 = pd.read_csv(STAGE2_DIR / "configs" / "exp_g_selected_100.csv").set_index("sample_id")
    noise_cfg = pd.read_csv(STAGE2_DIR / "configs" / "exp_g_noise_realizations.csv").set_index(["sample_id", "sigma_um", "rep"])
    bias_cfg = pd.read_csv(STAGE2_DIR / "configs" / "exp_g_common_mode_bias.csv").set_index(["sample_id", "bias_x_um"])

    rows = []
    # Reuse sigma=0 from Exp F
    if not df_f.empty and "sample_id" in df_f.columns:
        f_sub = df_f[df_f["sample_id"].isin(base100.index)]
    else:
        f_sub = pd.DataFrame()
    for _, r in f_sub.iterrows():
        rows.append(
            {
                "mode": "gaussian",
                "sample_id": int(r["sample_id"]),
                "sigma_um": 0.0,
                "rep": 0,
                "bias_um": 0.0,
                "status": r["status"],
                "geom_mae_um": float(r["geom_mae_um"]),
                "geom_rmse_um": float(r["geom_rmse_um"]),
                "fwd_vs_clean_mean_um": float(r["fwd_mean_err_um"]),
                "fwd_vs_clean_max_um": float(r["fwd_max_err_um"]),
                "fwd_vs_noisy_mean_um": float(r["fwd_mean_err_um"]),
                "fwd_vs_noisy_max_um": float(r["fwd_max_err_um"]),
            }
        )

    for exp_id, mode_label in [("exp_g_noise", "gaussian"), ("exp_g_bias", "common_mode_bias")]:
        for item in db.get_completed_results(exp_id):
            sid = int(item["config_id"])
            sig = float(item["noise_sigma_um"])
            rep = int(item["noise_rep"])
            res = item["result"]
            r_true = base100.loc[sid]
            true_w = np.array([[float(r_true[f"w{k}_dx_m"]), float(r_true[f"w{k}_dy_m"])] for k in range(1, 5)])
            if mode_label == "gaussian":
                rc = noise_cfg.loc[(sid, sig, rep)]
                sigma_val, bias_val = sig, 0.0
            else:
                rc = bias_cfg.loc[(sid, sig)]
                sigma_val, bias_val = 0.0, sig
            pred_w = np.array([[float(rc[f"pred_w{k}_dx_m"]), float(rc[f"pred_w{k}_dy_m"])] for k in range(1, 5)])
            geom_mae = float(1.0e6 * np.mean(np.abs(pred_w - true_w)))
            geom_rmse = float(1.0e6 * np.sqrt(np.mean(np.square(pred_w - true_w))))
            m_clean = res.get("match_vs_true", {})
            m_noisy = res.get("match_vs_noisy", {})
            rows.append(
                {
                    "mode": mode_label,
                    "sample_id": sid,
                    "sigma_um": sigma_val,
                    "rep": rep,
                    "bias_um": bias_val,
                    "status": res.get("status"),
                    "geom_mae_um": geom_mae,
                    "geom_rmse_um": geom_rmse,
                    "fwd_vs_clean_mean_um": m_clean.get("mean_um", np.nan),
                    "fwd_vs_clean_max_um": m_clean.get("max_um", np.nan),
                    "fwd_vs_noisy_mean_um": m_noisy.get("mean_um", np.nan),
                    "fwd_vs_noisy_max_um": m_noisy.get("max_um", np.nan),
                }
            )

    df_g = pd.DataFrame(rows)
    out_g = STAGE2_DIR / "results" / "noisy_forward_consistency"
    out_g.mkdir(parents=True, exist_ok=True)
    df_g.to_parquet(out_g / "noisy_forward_all.parquet", index=False)
    df_g.to_csv(out_g / "noisy_forward_all.csv", index=False)

    if len(df_g):
        g_sum = []
        for (mode, sig, bias), grp in df_g.groupby(["mode", "sigma_um", "bias_um"], sort=True):
            n_tot = len(grp)
            acc = grp[grp["status"] == "accepted"]
            n_acc = len(acc)
            g_sum.append(
                {
                    "mode": mode,
                    "sigma_um": sig,
                    "bias_um": bias,
                    "n_attempted": n_tot,
                    "n_accepted": n_acc,
                    "accepted_pct": 100.0 * n_acc / n_tot,
                    "failure_rate_pct": 100.0 * (n_tot - n_acc) / n_tot,
                    "geom_mae_um": float(grp["geom_mae_um"].mean()),
                    "geom_rmse_um": float(np.sqrt(np.mean(np.square(grp["geom_rmse_um"])))),
                    "fwd_vs_clean_mean_um": float(acc["fwd_vs_clean_mean_um"].mean()) if n_acc else np.nan,
                    "fwd_vs_clean_median_um": float(acc["fwd_vs_clean_mean_um"].median()) if n_acc else np.nan,
                    "fwd_vs_clean_p95_um": float(np.percentile(acc["fwd_vs_clean_mean_um"], 95.0)) if n_acc else np.nan,
                    "fwd_vs_noisy_mean_um": float(acc["fwd_vs_noisy_mean_um"].mean()) if n_acc else np.nan,
                    "fwd_vs_noisy_median_um": float(acc["fwd_vs_noisy_mean_um"].median()) if n_acc else np.nan,
                    "fwd_vs_noisy_p95_um": float(np.percentile(acc["fwd_vs_noisy_mean_um"], 95.0)) if n_acc else np.nan,
                }
            )
        pd.DataFrame(g_sum).to_csv(STAGE2_DIR / "tables" / "noisy_forward_summary.csv", index=False)
    return df_g


def export_exp_i(db: CheckpointDB) -> pd.DataFrame:
    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv").set_index("sample_id")
    items = db.get_completed_results("exp_i_observables")
    rows_100 = []
    opp_50 = {}
    for item in items:
        sid = int(item["config_id"])
        h_mm = round(float(item["mesh_mm"]), 4)
        res = item["result"]
        if h_mm == 0.050:
            opp_50[sid] = res.get("opposite_phase", {})
            continue
        r_src = exp_a.loc[sid]
        in_ph = res.get("in_phase", {})
        opp = res.get("opposite_phase", {})
        in_mins = in_ph.get("minima_m", [])
        opp_mins = opp.get("minima_m", [])
        row: dict[str, Any] = {
            "sample_id": sid,
            "stratum": str(r_src["stratum"]),
            "in_phase_status": in_ph.get("status", res.get("status")),
            "opp_phase_status": opp.get("status", "missing"),
            "t_total_reused_s": res.get("t_total_s", np.nan),
            "t_opp_solve_only_s": opp.get("t_solve_s", np.nan),
        }
        for k in range(1, 5):
            for ax in ("x", "y"):
                row[f"w{k}_d{ax}_m"] = float(r_src[f"w{k}_d{ax}_m"])
                row[f"f{k}_d{ax}_m"] = float(r_src[f"f{k}_d{ax}_m"])
        for k in range(1, 4):
            row[f"in_min{k}_x_m"] = float(in_mins[k - 1][0]) if len(in_mins) == 3 else np.nan
            row[f"in_min{k}_y_m"] = float(in_mins[k - 1][1]) if len(in_mins) == 3 else np.nan
            psi_l = in_ph.get("psi_values", [])
            eig_l = in_ph.get("hessian_eigenvalues", [])
            row[f"in_min{k}_psi"] = float(psi_l[k - 1]) if len(psi_l) == 3 else np.nan
            row[f"in_min{k}_eig1"] = float(eig_l[k - 1][0]) if len(eig_l) == 3 else np.nan
            row[f"in_min{k}_eig2"] = float(eig_l[k - 1][1]) if len(eig_l) == 3 else np.nan
        row["opp_min_x_m"] = float(opp_mins[0][0]) if len(opp_mins) == 1 else np.nan
        row["opp_min_y_m"] = float(opp_mins[0][1]) if len(opp_mins) == 1 else np.nan
        opp_psi = opp.get("psi_values", [])
        opp_eig = opp.get("hessian_eigenvalues", [])
        row["opp_min_psi"] = float(opp_psi[0]) if len(opp_psi) == 1 else np.nan
        row["opp_min_eig1"] = float(opp_eig[0][0]) if len(opp_eig) == 1 else np.nan
        row["opp_min_eig2"] = float(opp_eig[0][1]) if len(opp_eig) == 1 else np.nan
        rows_100.append(row)

    df_i = pd.DataFrame(rows_100)
    out_i = STAGE2_DIR / "results" / "additional_observables"
    out_i.mkdir(parents=True, exist_ok=True)
    if len(df_i):
        df_i.to_parquet(out_i / "additional_observables_200.parquet", index=False)
        df_i.to_csv(out_i / "additional_observables_200.csv", index=False)

    # Opposite-phase h=0.100 vs h=0.050 convergence on 50 configs
    conv_50 = []
    if len(df_i) and opp_50:
        df_i_idx = df_i.set_index("sample_id")
        for sid, o50 in opp_50.items():
            if sid in df_i_idx.index and o50.get("status") == "accepted":
                p100 = np.array([df_i_idx.loc[sid, "opp_min_x_m"], df_i_idx.loc[sid, "opp_min_y_m"]], dtype=float)
                p050 = np.array(o50["minima_m"][0], dtype=float)
                if np.all(np.isfinite(p100)):
                    conv_50.append(
                        {
                            "sample_id": sid,
                            "opp_disc_100_050_um": float(1.0e6 * np.linalg.norm(p100 - p050)),
                            "opp_100_x_mm": 1000.0 * p100[0],
                            "opp_100_y_mm": 1000.0 * p100[1],
                            "opp_050_x_mm": 1000.0 * p050[0],
                            "opp_050_y_mm": 1000.0 * p050[1],
                        }
                    )
        pd.DataFrame(conv_50).to_csv(out_i / "opposite_phase_convergence_50.csv", index=False)
    return df_i


def export_supplementary_examples(df_c: pd.DataFrame) -> None:
    """Save full FEM snapshots (.npz) and tables for 1 typical + 1 challenging supplementary example."""
    if df_c.empty:
        return
    supp_dir = STAGE2_DIR / "supplementary_examples"
    supp_dir.mkdir(parents=True, exist_ok=True)
    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv").set_index("sample_id")

    typ_row = df_c[df_c["selection_criterion"] == "typical_median_discrepancy"].sort_values("sample_id").iloc[0]
    chal_row = df_c[df_c["selection_criterion"] == "largest_050_vs_025_discrepancy"].sort_values("disc_050_025_mean_um", ascending=False).iloc[0]
    # Also include smallest-separation near-threshold case
    near_row = df_c[df_c["selection_criterion"] == "near_threshold_small_separation"].sort_values("min_sep_mm").iloc[0]

    selected = [
        ("typical_example", int(typ_row["sample_id"])),
        ("challenging_largest_disc_example", int(chal_row["sample_id"])),
        ("near_threshold_example", int(near_row["sample_id"])),
    ]
    supp_records = []
    for label, sid in selected:
        r_src = exp_a.loc[sid]
        fem = np.array([[float(r_src[f"f{k}_dx_m"]), float(r_src[f"f{k}_dy_m"])] for k in range(1, 5)])
        for h_mm in (0.100, 0.050):
            res = evaluate_fem_configuration(
                fem,
                central_mesh_size_mm=h_mm,
                return_field_snapshot=True,
                keep_gmsh_alive=True,
            )
            snap = res.pop("in_phase_snapshot", None)
            if snap is not None:
                npz_path = supp_dir / f"{label}_sid{sid}_h{int(round(h_mm*1000)):03d}um.npz"
                np.savez_compressed(
                    npz_path,
                    points_m=snap["points_m"],
                    triangles=snap["triangles"],
                    potential_v=snap["potential_v"],
                    nodal_e=snap["nodal_e"],
                    electrode_centers_m=snap["electrode_centers_m"],
                    minima_m=np.array(res["in_phase"]["minima_m"]),
                )
            supp_records.append(
                {
                    "example_label": label,
                    "sample_id": sid,
                    "stratum": str(r_src["stratum"]),
                    "h_mm": h_mm,
                    "node_count": res["node_count"],
                    "triangle_count": res["triangle_count"],
                    "min_sep_mm": 1000.0 * float(res["in_phase"]["min_pairwise_distance_m"]),
                    "minima_m": json.dumps(res["in_phase"]["minima_m"]),
                    "rel_res": res["in_phase"]["relative_free_residual"],
                }
            )
    pd.DataFrame(supp_records).to_csv(STAGE2_DIR / "tables" / "supplementary_examples_table.csv", index=False)


def export_paired_h0500_comparisons(db: CheckpointDB, df_f100: pd.DataFrame, df_h100: pd.DataFrame) -> None:
    """Compare paired historical h=0.500 mm (2ad37a6) vs manuscript h=0.100 mm on Exp F and Exp H."""
    # Exp F paired comparison
    items_f500 = db.get_completed_results("exp_f_forward_1000_h0500")
    if items_f500 and not df_f100.empty:
        rows_f500 = []
        per_cfg_3errs = []
        for item in items_f500:
            sid = int(item["config_id"])
            res = item["result"]
            match = res.get("match_vs_true", {})
            dists = match.get("distances_um", [])
            if len(dists) == 3 and res.get("status") == "accepted":
                per_cfg_3errs.append(dists)
            rows_f500.append(
                {
                    "sample_id": sid,
                    "status_h0500": res.get("status"),
                    "fwd_mean_err_h0500_um": match.get("mean_um", np.nan),
                    "fwd_max_err_h0500_um": match.get("max_um", np.nan),
                }
            )
        df_f500 = pd.DataFrame(rows_f500)
        merged_f = df_f100.merge(df_f500, on="sample_id", how="inner")
        merged_f.to_csv(STAGE2_DIR / "results" / "forward_consistency" / "forward_consistency_1000_paired_h0500_vs_h0100.csv", index=False)
        flat_500 = np.asarray(per_cfg_3errs, dtype=float).ravel() if per_cfg_3errs else np.empty(0)
        s500 = summarize_array(flat_500)
        cis500 = bootstrap_config_cis(per_cfg_3errs)
        s100_rows = pd.read_csv(STAGE2_DIR / "tables" / "forward_consistency_summary.csv")
        comp_rows = []
        for _, r in s100_rows.iterrows():
            k = r["metric"]
            lo, hi = cis500.get(k, (np.nan, np.nan))
            comp_rows.append(
                {
                    "metric": k,
                    "h0100_value_um": r["value_um"],
                    "h0100_ci95_low": r["ci95_low_um"],
                    "h0100_ci95_high": r["ci95_high_um"],
                    "h0500_value_um": s500.get(k, np.nan),
                    "h0500_ci95_low": lo,
                    "h0500_ci95_high": hi,
                    "h0100_accepted": int(r["n_accepted"]),
                    "h0500_accepted": int((df_f500["status_h0500"] == "accepted").sum()),
                }
            )
        pd.DataFrame(comp_rows).to_csv(STAGE2_DIR / "tables" / "forward_consistency_h0500_vs_h0100.csv", index=False)

    # Exp H paired acceptance comparison (McNemar 2x2 table)
    items_h500 = db.get_completed_results("exp_h_acceptance_1000_h0500")
    if items_h500 and not df_h100.empty:
        rows_h500 = [
            {
                "proposal_id": int(it["config_id"]),
                "status_h0500": it["result"].get("status"),
                "min_sep_h0500_mm": 1000.0 * float(it["result"].get("in_phase", {}).get("min_pairwise_distance_m"))
                if it["result"].get("in_phase", {}).get("min_pairwise_distance_m") is not None else np.nan,
            }
            for it in items_h500
        ]
        df_h500 = pd.DataFrame(rows_h500)
        mh = df_h100.merge(df_h500, on="proposal_id", how="inner")
        mh.to_csv(STAGE2_DIR / "results" / "acceptance_rate" / "acceptance_rate_1000_paired_h0500_vs_h0100.csv", index=False)
        a100 = mh["status"] == "accepted"
        a500 = mh["status_h0500"] == "accepted"
        n_both = int((a100 & a500).sum())
        n_100_only = int((a100 & ~a500).sum())
        n_500_only = int((~a100 & a500).sum())
        n_neither = int((~a100 & ~a500).sum())
        disc_n = n_100_only + n_500_only
        mcnemar_p = float(stats.binomtest(min(n_100_only, n_500_only), disc_n, 0.5).pvalue) if disc_n > 0 else 1.0
        paired_tbl = pd.DataFrame(
            [
                {
                    "n_total": len(mh),
                    "h0100_accepted": int(a100.sum()),
                    "h0100_rate_pct": 100.0 * a100.mean(),
                    "h0500_accepted": int(a500.sum()),
                    "h0500_rate_pct": 100.0 * a500.mean(),
                    "accepted_both": n_both,
                    "accepted_h0100_only": n_100_only,
                    "accepted_h0500_only": n_500_only,
                    "rejected_both": n_neither,
                    "mcnemar_exact_p": mcnemar_p,
                }
            ]
        )
        paired_tbl.to_csv(STAGE2_DIR / "tables" / "acceptance_rate_h0500_vs_h0100.csv", index=False)


def export_exp_d_summary() -> None:
    p = STAGE2_DIR / "results" / "interpolation_comparison" / "interp_comparison_results.csv"
    if not p.is_file():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    rows = []
    for h_mm, grp in df.groupby("h_mm", sort=True):
        for col in ("p1_vs_p2_mean_um", "p1_vs_poly_mean_um", "p2_vs_poly_mean_um"):
            s = summarize_array(grp[col].dropna().to_numpy())
            rows.append({"h_mm": h_mm, "comparison": col, "n": int(grp[col].notna().sum()), **s})
    pd.DataFrame(rows).to_csv(STAGE2_DIR / "tables" / "interpolation_comparison_summary.csv", index=False)


def main() -> int:
    db_path = STAGE2_DIR / "checkpoints" / "stage02.sqlite"
    with CheckpointDB(db_path) as db:
        df_b, df_c = export_exp_b_and_c(db)
        print(f"Exported Exp B ({len(df_b)} rows) and Exp C ({len(df_c)} rows).", flush=True)
        df_f = export_exp_f(db)
        print(f"Exported Exp F ({len(df_f)} rows).", flush=True)
        df_h = export_exp_h(db)
        print(f"Exported Exp H ({len(df_h)} rows).", flush=True)
        df_g = export_exp_g(db, df_f)
        print(f"Exported Exp G ({len(df_g)} rows).", flush=True)
        df_i = export_exp_i(db)
        print(f"Exported Exp I ({len(df_i)} rows).", flush=True)
        export_paired_h0500_comparisons(db, df_f, df_h)
    export_exp_d_summary()
    export_supplementary_examples(df_c)
    print("Exported supplementary example snapshots and summary tables.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
