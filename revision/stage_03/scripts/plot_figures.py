"""Publication-quality vector PDF + PNG figures and underlying CSV exports for Stage 3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from stage3_common import MICROMETRES_PER_METRE, STAGE3_DIR, W_TARGET_COLS, csv_out  # noqa: E402


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str, df_csv: pd.DataFrame | None = None) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    if df_csv is not None:
        df_csv.to_csv(fig_dir / f"{stem}.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all Stage 3 publication figures and figure CSVs.")
    parser.add_argument("--fig-dir", type=Path, default=STAGE3_DIR / "figures")
    args = parser.parse_args(argv)
    fig_dir = Path(args.fig_dir)

    summary_df = pd.read_csv(STAGE3_DIR / "results" / "feature_comparison" / "model_summary.csv")
    marg_ci = pd.read_csv(STAGE3_DIR / "results" / "bootstrap" / "marginal_bootstrap_ci.csv")
    boot_comp = pd.read_csv(STAGE3_DIR / "results" / "bootstrap" / "paired_bootstrap_comparisons.csv")
    per_seed = pd.read_csv(STAGE3_DIR / "results" / "feature_comparison" / "per_seed_metrics.csv")
    comp_r2 = pd.read_csv(STAGE3_DIR / "tables" / "component_r2_summary.csv")
    lc_df = pd.read_csv(STAGE3_DIR / "results" / "learning_curves" / "learning_curves_summary.csv")
    noise_sum = pd.read_csv(STAGE3_DIR / "results" / "noise_robustness" / "gaussian_noise_summary.csv")
    noise_pair = pd.read_csv(STAGE3_DIR / "results" / "noise_robustness" / "gaussian_noise_paired_diff.csv")
    dataset_df = pd.read_parquet(STAGE3_DIR / "datasets" / "extended_observables_5000.parquet")
    mode_df = pd.read_csv(STAGE3_DIR / "results" / "ablation" / "physical_mode_decomposition.csv")

    # Helper to load seed-42 CI
    ci42 = marg_ci.loc[marg_ci["scope"] == "seed42"].copy()

    # 1 & 2. Coordinate MAE & RMSE comparison across primary feature sets + baselines
    order_models = [
        "MLP-6", "MLP-8", "MLP-10", "MLP-16", "MLP-16-log",
        "MLP-6-hist-500", "MLP-6-orig-full-h0100",
        "MLP-opt-6", "MLP-opt-8",
        "RF-6", "RF-8", "Ridge-6", "Ridge-8",
    ]
    sub_sum = summary_df.set_index("model_label").reindex([m for m in order_models if m in set(summary_df["model_label"])]).reset_index()

    for metric_col, ci_name, stem, ylabel in (
        ("mae_mean_um", "coordinate_mae_um", "fig01_coordinate_mae_comparison", "Held-out coordinate MAE (um)"),
        ("rmse_mean_um", "coordinate_rmse_um", "fig02_coordinate_rmse_comparison", "Held-out coordinate RMSE (um)"),
    ):
        fig, ax = plt.subplots(figsize=(9.2, 4.6))
        colors = ["#1f77b4" if "6" in m and "opt" not in m else "#2ca02c" if "8" in m else "#ff7f0e" if "10" in m else "#9467bd" if "16" in m else "#7f7f7f" for m in sub_sum["model_label"]]
        x = np.arange(len(sub_sum))
        sd_col = "mae_sd_um" if "mae" in metric_col else "rmse_sd_um"
        yerr = sub_sum[sd_col].fillna(0.0).to_numpy()
        ax.bar(x, sub_sum[metric_col], yerr=yerr, capsize=3, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.9)
        for xi, val in zip(x, sub_sum[metric_col]):
            ax.text(xi, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub_sum["model_label"], rotation=32, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_ylim(0, max(sub_sum[metric_col]) * 1.15)
        _save_fig(fig, fig_dir, stem, sub_sum[["model_label", metric_col, sd_col]])

    # 3. Paired improvement confidence intervals (10,000 resamples, seed42 + ens5)
    b42 = boot_comp.loc[boot_comp["scope"] == "seed42"].copy()
    b42["label"] = b42["model_baseline"] + " -> " + b42["model_improved"]
    keep_pairs = [
        "MLP-6 -> MLP-8", "MLP-8 -> MLP-10", "MLP-10 -> MLP-16", "MLP-8 -> MLP-16",
        "MLP-16 -> MLP-16-log", "MLP-6 -> MLP-6-hist-500", "Ridge-6 -> Ridge-8", "RF-6 -> RF-8", "MLP-opt-6 -> MLP-opt-8"
    ]
    b_plot = b42.set_index("label").reindex([k for k in keep_pairs if k in set(b42["label"])]).reset_index()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    y_pos = np.arange(len(b_plot))
    vals = b_plot["mae_abs_reduction_um"].to_numpy()
    los = vals - b_plot["mae_abs_ci95_low_um"].to_numpy()
    his = b_plot["mae_abs_ci95_high_um"].to_numpy() - vals
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    col_ci = ["#2ca02c" if ex else "#7f7f7f" for ex in b_plot["mae_ci95_excludes_zero"]]
    ax.errorbar(vals, y_pos, xerr=[los, his], fmt="o", color="#111111", ecolor="#1f77b4", elinewidth=2.0, capsize=4)
    for yi, v, c in zip(y_pos, vals, col_ci):
        ax.plot(v, yi, "o", color=c, markersize=7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(b_plot["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Paired coordinate MAE reduction (baseline minus extended, um) [95% bootstrap CI]")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    _save_fig(fig, fig_dir, "fig03_paired_improvement_ci", b_plot)

    # 4. Component-wise R^2 comparison (F-order components across MLP-6/8/10/16 mean5)
    f_comp_cols = ["f1_dx_m", "f1_dy_m", "f2_dx_m", "f2_dy_m", "f3_dx_m", "f3_dy_m", "f4_dx_m", "f4_dy_m"]
    r2_models = [("MLP-6_mean5", "MLP-6"), ("MLP-8_mean5", "MLP-8"), ("MLP-10_mean5", "MLP-10"), ("MLP-16_mean5", "MLP-16")]
    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    xc = np.arange(len(f_comp_cols))
    w = 0.19
    r2_export = []
    for idx, (m_id, lbl) in enumerate(r2_models):
        sub = comp_r2.loc[comp_r2["model"] == m_id].set_index("component").reindex(f_comp_cols)
        ax.bar(xc + (idx - 1.5) * w, sub["r2"], width=w, label=lbl, edgecolor="#222222", linewidth=0.5)
        for comp, r2v, maev in zip(f_comp_cols, sub["r2"], sub["mae_um"]):
            r2_export.append({"model_label": lbl, "component": comp, "r2": r2v, "mae_um": maev})
    ax.set_xticks(xc)
    ax.set_xticklabels(["F1 dx", "F1 dy", "F2 dx", "F2 dy", "F3 dx", "F3 dy", "F4 dx", "F4 dy"])
    ax.set_ylabel("Component R^2")
    lo_r2 = max(0.0, min(r["r2"] for r in r2_export) - 0.04)
    ax.set_ylim(lo_r2, 1.005)
    ax.legend(ncol=4, loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    _save_fig(fig, fig_dir, "fig04_component_r2_comparison", pd.DataFrame(r2_export))

    # 5 & 6. Position-error ECDF and residual distribution comparison (seed 42 predictions)
    fig5, ax5 = plt.subplots(figsize=(7.6, 4.8))
    fig6, ax6 = plt.subplots(figsize=(7.6, 4.8))
    ecdf_rows = []
    res_hist_rows = []
    bins_res = np.linspace(-450, 450, 46)
    centers_res = 0.5 * (bins_res[:-1] + bins_res[1:])
    for lbl, col in (("MLP-6", "#1f77b4"), ("MLP-8", "#2ca02c"), ("MLP-10", "#ff7f0e"), ("MLP-16", "#9467bd")):
        p_row = per_seed.loc[(per_seed["model_label"] == lbl) & (per_seed["seed"] == 42)].iloc[0]
        arr = np.load(STAGE3_DIR.parent.parent / p_row["pred_path"])
        r_um = arr["residual_w_um"]
        pos_err = np.linalg.norm(r_um.reshape(-1, 4, 2), axis=2).ravel()
        s_pos = np.sort(pos_err)
        cdf = np.linspace(1.0 / len(s_pos), 1.0, len(s_pos))
        ax5.plot(s_pos, cdf, label=lbl, color=col, linewidth=1.8)
        for q in (0.50, 0.90, 0.95, 0.99):
            ecdf_rows.append({"model_label": lbl, "quantile": q, "position_error_um": float(np.quantile(s_pos, q))})

        counts, _ = np.histogram(r_um.ravel(), bins=bins_res, density=True)
        ax6.plot(centers_res, counts, label=lbl, color=col, linewidth=1.8)
        for c_r, d_r in zip(centers_res, counts):
            res_hist_rows.append({"model_label": lbl, "bin_center_um": float(c_r), "density": float(d_r)})

    ax5.set_xlabel("2D electrode-position error (um)")
    ax5.set_ylabel("Empirical cumulative probability")
    ax5.set_xlim(0, 450)
    ax5.grid(linestyle=":", alpha=0.5)
    ax5.legend(loc="lower right")
    _save_fig(fig5, fig_dir, "fig05_position_error_ecdf", pd.DataFrame(ecdf_rows))

    ax6.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    ax6.set_xlabel("Signed coordinate residual (predicted minus truth, um)")
    ax6.set_ylabel("Probability density (1/um)")
    ax6.grid(linestyle=":", alpha=0.5)
    ax6.legend(loc="upper right")
    _save_fig(fig6, fig_dir, "fig06_residual_distribution_comparison", pd.DataFrame(res_hist_rows))

    # 7. Learning curves
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for lbl, col, mk in (("MLP-6", "#1f77b4", "o"), ("MLP-8", "#2ca02c", "s"), ("MLP-10", "#ff7f0e", "^"), ("MLP-16", "#9467bd", "D")):
        sub = lc_df.loc[lc_df["model_label"] == lbl].sort_values("requested_n_train")
        ax.errorbar(sub["actual_n_train"], sub["mae_mean_um"], yerr=sub["mae_sd_um"].fillna(0.0), marker=mk, color=col, capsize=3, linewidth=1.8, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks([250, 500, 1000, 2000, 4000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Training configurations (N_train)")
    ax.set_ylabel("Held-out coordinate MAE (um, mean +/- SD across 3 seeds)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    _save_fig(fig, fig_dir, "fig07_learning_curves", lc_df)

    # 8. Gaussian noise robustness + paired gap
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for lbl, col, mk in (("MLP-6", "#1f77b4", "o"), ("MLP-8", "#2ca02c", "s")):
        sub = noise_sum.loc[noise_sum["model_label"] == lbl].sort_values("sigma_um")
        ax_l.errorbar(sub["sigma_um"], sub["mae_mean_um"], yerr=sub["mae_sd_um"].fillna(0.0), marker=mk, color=col, capsize=3, linewidth=1.8, label=lbl)
    ax_l.set_xlabel("Gaussian coordinate noise sigma (um)")
    ax_l.set_ylabel("Held-out coordinate MAE (um)")
    ax_l.grid(linestyle=":", alpha=0.5)
    ax_l.legend(loc="upper left")

    ax_r.errorbar(noise_pair["sigma_um"], noise_pair["mae_diff_mean_um"], yerr=noise_pair["mae_diff_sd_um"].fillna(0.0), marker="o", color="#2ca02c", capsize=3, linewidth=1.8)
    ax_r.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax_r.set_xlabel("Gaussian coordinate noise sigma (um)")
    ax_r.set_ylabel("Paired MAE advantage: MLP-6 minus MLP-8 (um)")
    ax_r.grid(linestyle=":", alpha=0.5)
    _save_fig(fig, fig_dir, "fig08_gaussian_noise_robustness", noise_sum.merge(noise_pair, on="sigma_um", how="left"))

    # 9. Opposite-phase minimum coordinate distribution
    v_df = dataset_df.loc[dataset_df["valid_all_features"] == True].copy()  # noqa: E712
    opp_x_um = v_df["opp_min_x_m"].to_numpy() * 1e6
    opp_y_um = v_df["opp_min_y_m"].to_numpy() * 1e6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.4))
    hb = ax1.hexbin(opp_x_um, opp_y_um, gridsize=38, cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax1, label="Configuration count")
    ax1.set_aspect("equal")
    ax1.set_xlabel("Opposite-phase minimum x_opp (um)")
    ax1.set_ylabel("Opposite-phase minimum y_opp (um)")
    ax1.grid(linestyle=":", alpha=0.4)

    r_um = np.hypot(opp_x_um, opp_y_um)
    ax2.hist(r_um, bins=40, color="#1f77b4", edgecolor="#222222", alpha=0.85)
    ax2.set_xlabel("Opposite-phase radial offset sqrt(x_opp^2 + y_opp^2) (um)")
    ax2.set_ylabel("Configuration count (N = 5,000)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    _save_fig(
        fig,
        fig_dir,
        "fig09_opposite_phase_minima_distribution",
        pd.DataFrame({"sample_id": v_df["sample_id"], "opp_min_x_um": opp_x_um, "opp_min_y_um": opp_y_um, "opp_min_r_um": r_um}),
    )

    # 10. Curvature observables distribution (opp_eig1/2 vs in_min_eig1/2)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.0, 4.4))
    ax_a.hist(v_df["opp_min_eig1"] / 1e8, bins=40, alpha=0.8, label="lambda_1", color="#1f77b4", edgecolor="#222222")
    ax_a.set_xlabel("Opposite-phase principal curvature lambda_1 (10^8 V^2/m^4)")
    ax_a.set_ylabel("Configuration count")
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)

    for k, col in ((1, "#1f77b4"), (2, "#2ca02c"), (3, "#ff7f0e")):
        vals_log = np.log10(np.maximum(v_df[f"in_min{k}_eig1"].to_numpy(), 1.0e-12))
        ax_b.hist(vals_log, bins=40, alpha=0.55, label=f"in-phase min{k} lambda_1", color=col)
    ax_b.set_xlabel("log10(In-phase principal curvature lambda_1 [V^2/m^4])")
    ax_b.set_ylabel("Configuration count")
    ax_b.legend(loc="upper left")
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    _save_fig(
        fig,
        fig_dir,
        "fig10_curvature_observables_distribution",
        v_df[["sample_id", "opp_min_eig1", "opp_min_eig2", "in_min1_eig1", "in_min2_eig1", "in_min3_eig1"]],
    )

    # 11. Physical symmetry-mode RMSE decomposition
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    modes_order = sorted(mode_df["mode"].unique())
    xm = np.arange(len(modes_order))
    for idx, (lbl, col) in enumerate((("MLP-6", "#1f77b4"), ("MLP-8", "#2ca02c"), ("MLP-10", "#ff7f0e"), ("MLP-16", "#9467bd"))):
        sub = mode_df.loc[mode_df["model_label"] == lbl].set_index("mode").reindex(modes_order)
        ax.bar(xm + (idx - 1.5) * 0.19, sub["mode_rmse_mean_um"], width=0.19, label=lbl, color=col, edgecolor="#222222", linewidth=0.5)
    ax.set_xticks(xm)
    ax.set_xticklabels([m.replace("_", "\n") for m in modes_order], fontsize=8.2)
    ax.set_ylabel("Mode projection RMSE (um)")
    ax.legend(ncol=4, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    _save_fig(fig, fig_dir, "fig11_physical_mode_error_decomposition", mode_df)

    # Figure manifest classifying Main vs Supplementary
    manifest_rows = [
        {"figure_id": "fig01", "stem": "fig01_coordinate_mae_comparison", "placement": "Main Manuscript", "description": "Held-out coordinate MAE across MLP-6/8/10/16, references, Ridge, and RF"},
        {"figure_id": "fig02", "stem": "fig02_coordinate_rmse_comparison", "placement": "Supplementary Material", "description": "Held-out coordinate RMSE across primary and reference models"},
        {"figure_id": "fig03", "stem": "fig03_paired_improvement_ci", "placement": "Main Manuscript", "description": "10,000-resample paired bootstrap 95% CIs for MAE reductions"},
        {"figure_id": "fig04", "stem": "fig04_component_r2_comparison", "placement": "Main Manuscript", "description": "Component-wise R^2 across all 8 physical F-order electrode displacements"},
        {"figure_id": "fig05", "stem": "fig05_position_error_ecdf", "placement": "Main Manuscript", "description": "Empirical CDF of 2D electrode-position error for MLP-6/8/10/16"},
        {"figure_id": "fig06", "stem": "fig06_residual_distribution_comparison", "placement": "Supplementary Material", "description": "Signed coordinate residual distributions"},
        {"figure_id": "fig07", "stem": "fig07_learning_curves", "placement": "Main Manuscript", "description": "Sample efficiency learning curves N_train = 250..4000 (3 seeds)"},
        {"figure_id": "fig08", "stem": "fig08_gaussian_noise_robustness", "placement": "Main Manuscript", "description": "MAE degradation and paired MLP-8 advantage under Gaussian noise sigma = 0..50 um"},
        {"figure_id": "fig09", "stem": "fig09_opposite_phase_minima_distribution", "placement": "Supplementary Material", "description": "2D scatter and radial offset distribution of opposite-phase minima"},
        {"figure_id": "fig10", "stem": "fig10_curvature_observables_distribution", "placement": "Supplementary Material", "description": "Principal Hessian eigenvalues for opposite-phase and in-phase minima"},
        {"figure_id": "fig11", "stem": "fig11_physical_mode_error_decomposition", "placement": "Main Manuscript / Supplementary", "description": "Orthogonal 8D physical symmetry-mode RMSE decomposition explaining physical mechanism"},
    ]
    csv_out(STAGE3_DIR / "tables" / "figure_manifest.csv", manifest_rows)
    print(f"Generated {len(manifest_rows)} vector PDF/PNG figures and CSVs in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
