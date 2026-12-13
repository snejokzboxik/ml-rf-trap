"""Reproducible publication-quality vector PDF and PNG figures for Stage 2."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np
import pandas as pd

STAGE2_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = STAGE2_DIR / "figures"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "font.size": 9.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_mesh_convergence() -> None:
    df_b = pd.read_csv(STAGE2_DIR / "results" / "mesh_convergence" / "mesh_convergence_200.csv")
    df_c_path = STAGE2_DIR / "results" / "fine_mesh_validation" / "fine_mesh_10.csv"
    df_c = pd.read_csv(df_c_path) if df_c_path.is_file() else pd.DataFrame()

    # Fig 01: Discrepancy vs resolution step
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    pairs = [
        ("0.100 -> 0.050", df_b["disc_100_050_mean_um"].dropna().to_numpy()),
        ("0.050 -> 0.025", df_b["disc_050_025_mean_um"].dropna().to_numpy()),
    ]
    if not df_c.empty and "disc_025_0125_mean_um" in df_c:
        pairs.append(("0.025 -> 0.0125\n(Exp C, n=10)", df_c["disc_025_0125_mean_um"].dropna().to_numpy()))

    positions = np.arange(1, len(pairs) + 1)
    bp = ax.boxplot(
        [p[1] for p in pairs],
        positions=positions,
        widths=0.45,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#d62728", "linewidth": 1.6},
        boxprops={"facecolor": "#d9e6f2", "edgecolor": "#1f4e78", "linewidth": 1.0},
        whiskerprops={"color": "#1f4e78"},
        capprops={"color": "#1f4e78"},
    )
    if not df_c.empty:
        # Overlay Exp C individual trajectories
        for _, r in df_c.iterrows():
            ys = [r["disc_100_050_mean_um"], r["disc_050_025_mean_um"], r["disc_025_0125_mean_um"]]
            col = "#b2182b" if r["selection_criterion"] != "typical_median_discrepancy" else "#2166ac"
            ax.plot([1, 2, 3], ys, marker="o", ms=3.5, lw=0.9, alpha=0.65, color=col)
        ax.plot([], [], marker="o", color="#2166ac", lw=0.9, label="Exp C typical (n=4)")
        ax.plot([], [], marker="o", color="#b2182b", lw=0.9, label="Exp C near-threshold / top (n=6)")
        ax.legend(loc="upper right")

    ax.set_xticks(positions)
    ax.set_xticklabels([p[0] for p in pairs])
    ax.set_xlabel("Refinement step (mm)")
    ax.set_ylabel("Mean matched-minimum discrepancy (µm)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    _save(fig, "fig01_mesh_discrepancy_vs_resolution")

    # Fig 02: Distribution histograms
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    bins = np.linspace(0.0, 25.0, 36)
    ax.hist(df_b["disc_100_050_mean_um"].dropna(), bins=bins, alpha=0.55, label="0.100 vs 0.050 mm", color="#1f77b4", edgecolor="white")
    ax.hist(df_b["disc_050_025_mean_um"].dropna(), bins=bins, alpha=0.55, label="0.050 vs 0.025 mm", color="#ff7f0e", edgecolor="white")
    ax.hist(df_b["disc_100_025_mean_um"].dropna(), bins=bins, histtype="step", lw=1.6, label="0.100 vs 0.025 mm", color="#2ca02c")
    ax.set_xlabel("Mean matched-minimum discrepancy (µm)")
    ax.set_ylabel("Configuration count (out of 200)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    _save(fig, "fig02_mesh_discrepancy_distribution")

    # Fig 03: ECDF with ~103 um ML MAE reference line
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for col, lab, c in [
        ("disc_100_050_mean_um", "0.100 vs 0.050 mm", "#1f77b4"),
        ("disc_050_025_mean_um", "0.050 vs 0.025 mm", "#ff7f0e"),
        ("disc_100_025_mean_um", "0.100 vs 0.025 mm", "#2ca02c"),
    ]:
        v = np.sort(df_b[col].dropna().to_numpy())
        y = np.arange(1, len(v) + 1) / len(v)
        ax.step(v, y, where="post", lw=1.6, color=c, label=lab)
    ax.axvline(102.89, color="#d62728", linestyle="--", lw=1.4, label="MLP coordinate MAE (102.89 µm)")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 150.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Mean matched-minimum discrepancy (µm, log scale)")
    ax.set_ylabel("Cumulative probability")
    ax.legend(loc="lower right")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    _save(fig, "fig03_mesh_discrepancy_ecdf")

    # Fig 04: Discrepancy vs minimum pairwise separation
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    sep = df_b["h025_min_sep_mm"].to_numpy()
    ax.scatter(sep, df_b["disc_100_050_mean_um"], s=18, alpha=0.7, color="#1f77b4", label="0.100 vs 0.050 mm")
    ax.scatter(sep, df_b["disc_050_025_mean_um"], s=18, alpha=0.7, marker="^", color="#ff7f0e", label="0.050 vs 0.025 mm")
    ax.axvline(0.15, color="#d62728", linestyle="--", lw=1.2, label="Acceptance threshold (0.15 mm)")
    ax.set_xlabel("Minimum pairwise separation at h = 0.025 mm (mm)")
    ax.set_ylabel("Mean matched-minimum discrepancy (µm)")
    ax.set_xlim(0.0, 9.2)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.45)
    _save(fig, "fig04_mesh_sensitivity_vs_separation")


def plot_mlp_refined() -> None:
    p = STAGE2_DIR / "results" / "refined_input_ml" / "mlp_refined_input_summary.csv"
    if not p.is_file():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = np.arange(len(df))
    w = 0.25
    ax.bar(x - w, df["mae_um_common"], width=w, label="Coordinate MAE (stratified)", color="#1f77b4")
    ax.bar(x, df["mae_um_pop_weighted"], width=w, label="Coordinate MAE (pop-weighted)", color="#6baed6")
    ax.bar(x + w, df["rmse_um_common"], width=w, label="Coordinate RMSE (stratified)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(df["mesh_resolution"])
    ax.set_xlabel("FEM input mesh resolution")
    ax.set_ylabel("MLP electrode reconstruction error (µm)")
    ax.set_ylim(0, max(df["rmse_um_common"]) * 1.18)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    _save(fig, "fig05_mlp_error_vs_mesh_resolution")


def plot_forward_consistency() -> None:
    p = STAGE2_DIR / "results" / "forward_consistency" / "forward_consistency_1000.csv"
    if not p.is_file():
        return
    df = pd.read_csv(p)
    acc = df[df["status"] == "accepted"].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    errs = acc["fwd_mean_err_um"].dropna().to_numpy()
    ax1.hist(errs, bins=35, color="#1f77b4", edgecolor="white", alpha=0.85)
    ax1.axvline(np.mean(errs), color="#d62728", linestyle="--", lw=1.4, label=f"Mean: {np.mean(errs):.2f} µm")
    ax1.axvline(np.median(errs), color="#2ca02c", linestyle="-.", lw=1.4, label=f"Median: {np.median(errs):.2f} µm")
    ax1.set_xlabel("Per-configuration mean forward-consistency error (µm)")
    ax1.set_ylabel("Configuration count")
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    ax2.scatter(acc["geom_mae_um"], acc["fwd_mean_err_um"], s=12, alpha=0.45, color="#1f77b4")
    ax2.set_xlabel("Geometric electrode reconstruction MAE (µm)")
    ax2.set_ylabel("Mean forward-consistency error (µm)")
    ax2.grid(True, linestyle=":", alpha=0.45)
    _save(fig, "fig06_forward_consistency_1000")


def plot_noisy_forward() -> None:
    p = STAGE2_DIR / "tables" / "noisy_forward_summary.csv"
    if not p.is_file():
        return
    df = pd.read_csv(p)
    g = df[df["mode"] == "gaussian"].sort_values("sigma_um")
    if g.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    sig = g["sigma_um"].to_numpy()
    ax1.plot(sig, g["fwd_vs_clean_mean_um"], "o-", color="#1f77b4", lw=1.6, label="Mean vs noise-free minima")
    ax1.plot(sig, g["fwd_vs_clean_p95_um"], "o--", color="#1f77b4", alpha=0.7, label="P95 vs noise-free minima")
    ax1.plot(sig, g["fwd_vs_noisy_mean_um"], "s-", color="#ff7f0e", lw=1.6, label="Mean vs noisy input minima")
    ax1.set_xlabel("Gaussian coordinate noise σ (µm)")
    ax1.set_ylabel("Forward-consistency error (µm)")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax2.plot(sig, g["geom_mae_um"], "o-", color="#2ca02c", lw=1.6, label="Geometric MAE (µm)")
    ax2.set_xlabel("Gaussian coordinate noise σ (µm)")
    ax2.set_ylabel("Electrode geometric MAE (µm)", color="#2ca02c")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2b = ax2.twinx()
    ax2b.plot(sig, g["accepted_pct"], "s--", color="#d62728", lw=1.4, label="3-minima accepted (%)")
    ax2b.set_ylabel("Accepted 3-minima rate (%)", color="#d62728")
    ax2b.set_ylim(0, 105)
    _save(fig, "fig07_noisy_forward_consistency")


def plot_acceptance_rate() -> None:
    p = STAGE2_DIR / "tables" / "acceptance_rate_summary.csv"
    if not p.is_file():
        return
    df = pd.read_csv(p)
    df = df[df["count"] > 0].copy() if (df["count"] > 0).sum() >= 2 else df.copy()
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    y = np.arange(len(df))
    pct = df["pct"].to_numpy()
    err_lo = np.maximum(0.0, pct - df["wilson_ci95_low_pct"].to_numpy())
    err_hi = np.maximum(0.0, df["wilson_ci95_high_pct"].to_numpy() - pct)
    ax.barh(y, pct, xerr=[err_lo, err_hi], capsize=3, color="#4c72b0", edgecolor="#222222", alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(df["category"])
    ax.invert_yaxis()
    ax.set_xlabel("Percentage of 1,000 proposed geometries (% ± 95% Wilson CI)")
    ax.set_xlim(0, 105)
    for i, (val, cnt) in enumerate(zip(pct, df["count"])):
        ax.text(min(val + err_hi[i] + 1.5, 92.0), i, f"{val:.1f}% ({cnt})", va="center", fontsize=8.5)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    _save(fig, "fig08_acceptance_rejection_statistics")


def plot_supplementary_maps() -> None:
    supp_dir = STAGE2_DIR / "supplementary_examples"
    t_path = STAGE2_DIR / "tables" / "supplementary_examples_table.csv"
    if not t_path.is_file():
        return
    df = pd.read_csv(t_path)
    typ = df[(df["example_label"] == "typical_example") & (df["h_mm"] == 0.05)].iloc[0]
    chal = df[(df["example_label"] == "challenging_largest_disc_example") & (df["h_mm"] == 0.05)].iloc[0]

    panels = [
        ("typical_example", int(typ["sample_id"]), 0.100, "Typical (h=0.100 mm)"),
        ("typical_example", int(typ["sample_id"]), 0.050, "Typical (h=0.050 mm)"),
        ("challenging_largest_disc_example", int(chal["sample_id"]), 0.100, "Challenging (h=0.100 mm)"),
        ("challenging_largest_disc_example", int(chal["sample_id"]), 0.050, "Challenging (h=0.050 mm)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.6), sharex=True, sharey=True)
    for ax, (lab, sid, h_mm, tag) in zip(axes.ravel(), panels):
        npz_p = supp_dir / f"{lab}_sid{sid}_h{int(round(h_mm*1000)):03d}um.npz"
        if not npz_p.is_file():
            continue
        d = np.load(npz_p)
        pts = d["points_m"] * 1000.0
        tris = d["triangles"]
        e = d["nodal_e"]
        psi = np.log10(np.maximum(e[0] ** 2 + e[1] ** 2, 1.0e-6))
        tri = Triangulation(pts[0], pts[1], tris.T)
        cf = ax.tricontourf(tri, psi, levels=24, cmap="viridis")
        mins = d["minima_m"] * 1000.0
        ax.scatter(mins[:, 0], mins[:, 1], s=42, c="#ff2b2b", edgecolors="white", linewidths=0.8, zorder=5)
        ax.set_xlim(-8.5, 8.5)
        ax.set_ylim(-8.5, 8.5)
        ax.set_aspect("equal")
        ax.text(0.04, 0.94, f"ID {sid} | {tag}", transform=ax.transAxes, color="white", fontsize=8.5,
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 2.5})
    for ax in axes[1, :]:
        ax.set_xlabel("x (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("y (mm)")
    fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.82, label=r"$\log_{10}(\Psi\ [\mathrm{V^2/m^2}])$")
    _save(fig, "fig09_supplementary_potential_maps")


def plot_additional_observables() -> None:
    p = STAGE2_DIR / "results" / "additional_observables" / "additional_observables_200.csv"
    if not p.is_file():
        return
    df = pd.read_csv(p)
    valid = df[df["opp_phase_status"] == "accepted"].copy()
    if valid.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    ox = valid["opp_min_x_m"] * 1000.0
    oy = valid["opp_min_y_m"] * 1000.0
    ax1.scatter(ox, oy, s=18, alpha=0.75, color="#1f77b4")
    ax1.axhline(0, color="#999999", lw=0.7, ls="--")
    ax1.axvline(0, color="#999999", lw=0.7, ls="--")
    ax1.set_aspect("equal")
    ax1.set_xlabel("Opposite-phase minimum x (mm)")
    ax1.set_ylabel("Opposite-phase minimum y (mm)")
    ax1.grid(True, linestyle=":", alpha=0.45)

    r_opp = np.hypot(ox, oy)
    aniso = valid["opp_min_eig2"] / np.maximum(valid["opp_min_eig1"], 1.0e-12)
    ax2.scatter(r_opp, aniso, s=18, alpha=0.75, color="#ff7f0e")
    ax2.set_xlabel("Opposite-phase radial offset r (mm)")
    ax2.set_ylabel("Curvature eigenvalue ratio λ₂ / λ₁")
    ax2.grid(True, linestyle=":", alpha=0.45)
    _save(fig, "fig10_additional_observables_opposite_phase")


def plot_interp_comparison() -> None:
    p = STAGE2_DIR / "results" / "interpolation_comparison" / "interp_comparison_results.csv"
    if not p.is_file():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    groups = []
    labels = []
    for h_mm in (0.100, 0.050):
        sub = df[np.isclose(df["h_mm"], h_mm)]
        if not sub.empty:
            groups.append(sub["p1_vs_p2_mean_um"].dropna().to_numpy())
            labels.append(f"P1 vs P2\n(h={h_mm:.3f} mm)")
            groups.append(sub["p1_vs_poly_mean_um"].dropna().to_numpy())
            labels.append(f"P1 vs Poly3\n(h={h_mm:.3f} mm)")
    if not groups:
        return
    ax.boxplot(groups, tick_labels=labels, showfliers=True, patch_artist=True,
               boxprops={"facecolor": "#e5f5e0", "edgecolor": "#238b45"},
               medianprops={"color": "#d62728", "lw": 1.5})
    ax.set_ylabel("Mean matched-minimum difference (µm)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    _save(fig, "fig11_interpolation_and_p2_comparison")


def plot_parallel_scaling() -> None:
    df = pd.read_csv(STAGE2_DIR / "tables" / "hardware_benchmark.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    styles = [
        (0.100, "auto", "h=0.100 mm (direct LU)", "o-", "#1f77b4"),
        (0.050, "auto", "h=0.050 mm (direct LU)", "s-", "#ff7f0e"),
        (0.025, "amg_cg", "h=0.025 mm (AMG-CG)", "^-", "#2ca02c"),
        (0.025, "direct_splu", "h=0.025 mm (direct LU)", "v--", "#9467bd"),
    ]
    for h_mm, sm, lab, fmt, col in styles:
        sub = df[(np.isclose(df["h_mm"], h_mm)) & (df["solver_mode"] == sm)].sort_values("workers")
        if sub.empty:
            continue
        ax1.plot(sub["workers"], sub["throughput_configs_per_min"], fmt, color=col, lw=1.6, label=lab)
        ax2.plot(sub["workers"], sub["max_system_ram_pct"], fmt, color=col, lw=1.6, label=lab)
    ax1.set_xlabel("Worker processes")
    ax1.set_ylabel("Throughput (configs / min)")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax2.axhline(85.0, color="#d62728", linestyle="--", lw=1.2, label="85% RAM safety limit")
    ax2.set_xlabel("Worker processes")
    ax2.set_ylabel("Peak system RAM utilization (%)")
    ax2.set_ylim(30, 100)
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle=":", alpha=0.45)
    _save(fig, "fig12_parallel_scaling_performance")


def plot_provenance_and_decomposition() -> None:
    p_prov = STAGE2_DIR / "results" / "mesh_provenance" / "provenance_30_results.csv"
    p_dec = STAGE2_DIR / "results" / "mesh_provenance" / "residual_decomposition.csv"
    if not p_prov.is_file() or not p_dec.is_file():
        return
    df_p = pd.read_csv(p_prov)
    df_d = pd.read_csv(p_dec)
    if df_p.empty or df_d.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # Left: Stored dataset minima discrepancy by source-seed group
    seeds = sorted(df_p["seed_segment"].unique())
    x = np.arange(len(seeds))
    w = 0.35
    h500 = [df_p[(df_p["seed_segment"] == s) & (df_p["mesh_setting"] == "hist_2ad37a6")]["disc_vs_stored_max_um"].mean() for s in seeds]
    h100 = [df_p[(df_p["seed_segment"] == s) & (df_p["mesh_setting"] == "curr_104eb11")]["disc_vs_stored_mean_um"].mean() for s in seeds]
    ax1.bar(x - w / 2, h500, width=w, color="#2ca02c", label="h=0.500 mm (2ad37a6) max diff")
    ax1.bar(x + w / 2, h100, width=w, color="#d62728", label="h=0.100 mm (104eb11) mean diff")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(seeds, rotation=20, ha="right")
    ax1.set_ylabel("Discrepancy vs stored dataset (µm, log)")
    ax1.legend(loc="best")
    ax1.grid(axis="y", which="both", linestyle=":", alpha=0.45)

    # Right: Residual discrepancy decomposition across 10 Exp C configs
    cols = [
        ("loc_tight_lbfgs_050_um", "L-BFGS-B\ntol"),
        ("p1_alg6_vs_alg5_at_050_um", "Mesh alg\n(h=0.050)"),
        ("p1_alg6_vs_alg5_at_025_um", "Mesh alg\n(h=0.025)"),
        ("decoupled_p1_050_025_um", "P1 decoup\n50->25"),
        ("coupled_p1_050_025_um", "P1 coup\n50->25"),
        ("decoupled_p2_100_050_um", "P2 FEM\n100->50"),
    ]
    vals = [df_d[c].dropna().to_numpy() for c, _ in cols if c in df_d]
    labs = [l for c, l in cols if c in df_d]
    ax2.boxplot(vals, tick_labels=labs, showfliers=True, patch_artist=True,
                boxprops={"facecolor": "#deebf7", "edgecolor": "#3182bd"},
                medianprops={"color": "#d62728", "lw": 1.5})
    ax2.set_yscale("log")
    ax2.set_ylabel("Mean matched-minimum shift (µm, log)")
    ax2.grid(axis="y", which="both", linestyle=":", alpha=0.45)
    _save(fig, "fig13_provenance_and_residual_decomposition")


def main() -> int:
    plot_mesh_convergence()
    plot_mlp_refined()
    plot_forward_consistency()
    plot_noisy_forward()
    plot_acceptance_rate()
    plot_supplementary_maps()
    plot_additional_observables()
    plot_interp_comparison()
    plot_parallel_scaling()
    plot_provenance_and_decomposition()
    print(f"Generated figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
