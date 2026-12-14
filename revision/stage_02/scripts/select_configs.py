"""Deterministic configuration selection and noise realization generation for Stage 2."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rf_trap_forward.absolute_validation import wolfram_to_fem_absolute_displacements_m  # noqa: E402
from rf_trap_forward.dataset import sort_points_by_polar_angle  # noqa: E402
from rf_trap_forward.inverse_training import load_inverse_dataset, split_inverse_dataset  # noqa: E402


SEEDS = {
    "exp_a_stratified_200": 20260201,
    "exp_f_random_1000": 20260202,
    "exp_g_noise_100": 20260203,
    "exp_h_acceptance_1000": 20260204,
    "exp_d_interp_25": 20260205,
}


def main() -> int:
    dataset_path = REPO_ROOT / "validation_results" / "generated_dataset_merged_51974" / "synthetic_clean_ml.csv"
    model_path = REPO_ROOT / "validation_results" / "inverse_model_merged_51974" / "mlp.joblib"
    export_300_path = REPO_ROOT / "validation_results" / "prediction_export_merged_51974" / "prediction_dataset_300.csv"

    df = pd.read_csv(dataset_path)
    ds = load_inverse_dataset(dataset_path)
    split = split_inverse_dataset(ds, test_size=0.2, random_state=42)
    test_df = df.iloc[split.test_indices].copy().reset_index(drop=True)

    # Compute auxiliary geometric descriptors on held-out test set
    f_cols = [f"f{k}_d{ax}_m" for k in range(1, 5) for ax in ("x", "y")]
    w_cols = [f"w{k}_d{ax}_m" for k in range(1, 5) for ax in ("x", "y")]
    m_cols = [f"min{k}_{ax}_m" for k in range(1, 4) for ax in ("x", "y")]

    disp_norm_um = 1.0e6 * np.linalg.norm(test_df[f_cols].to_numpy(), axis=1)
    min_pts = test_df[m_cols].to_numpy().reshape(-1, 3, 2)
    max_min_radius_mm = 1.0e3 * np.max(np.linalg.norm(min_pts, axis=2), axis=1)
    d_mm = 1.0e3 * test_df["min_pairwise_distance_m"].to_numpy()

    test_df["disp_l2_norm_um"] = disp_norm_um
    test_df["max_min_radius_mm"] = max_min_radius_mm
    test_df["min_pairwise_distance_mm"] = d_mm

    # 1. Experiment A: 200 stratified configs across 5 separation strata (40 per stratum)
    strata_defs = [
        ("S1_<1.50mm", 0.0, 1.50),
        ("S2_1.50-2.50mm", 1.50, 2.50),
        ("S3_2.50-4.00mm", 2.50, 4.00),
        ("S4_4.00-5.50mm", 4.00, 5.50),
        ("S5_>=5.50mm", 5.50, 100.0),
    ]
    rng_a = np.random.default_rng(SEEDS["exp_a_stratified_200"])
    selected_parts = []
    strata_meta = []
    n_test = len(test_df)

    for label, lo, hi in strata_defs:
        sub = test_df[(test_df["min_pairwise_distance_mm"] >= lo) & (test_df["min_pairwise_distance_mm"] < hi)].copy()
        pop_count = len(sub)
        pop_frac = pop_count / n_test
        target_n = 40
        if pop_count <= target_n:
            chosen = sub.copy()
        else:
            # Sort by displacement L2 norm and draw uniformly across 40 quantile bins for even norm coverage
            sub = sub.sort_values("disp_l2_norm_um", kind="mergesort").reset_index(drop=True)
            bins = np.array_split(np.arange(len(sub)), target_n)
            picked_idx = [int(rng_a.choice(b)) for b in bins]
            chosen = sub.iloc[picked_idx].copy()
        chosen["stratum"] = label
        chosen["stratum_pop_count"] = pop_count
        chosen["stratum_pop_fraction"] = pop_frac
        chosen["sample_weight_pop"] = pop_frac / (len(chosen) / 200.0)
        selected_parts.append(chosen)
        strata_meta.append(
            {
                "stratum": label,
                "range_mm": [lo, hi],
                "test_pop_count": pop_count,
                "test_pop_fraction": round(pop_frac, 6),
                "selected_count": len(chosen),
            }
        )

    exp_a_df = pd.concat(selected_parts, ignore_index=True)
    assert len(exp_a_df) == 200 and exp_a_df["sample_id"].nunique() == 200
    exp_a_path = STAGE2_DIR / "configs" / "exp_a_selected_200.csv"
    exp_a_df.to_csv(exp_a_path, index=False)
    (STAGE2_DIR / "configs" / "exp_a_selection_meta.json").write_text(
        json.dumps(
            {
                "seed": SEEDS["exp_a_stratified_200"],
                "total_test_pool": n_test,
                "selected_count": len(exp_a_df),
                "strata": strata_meta,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Experiment D: 25 representative configs (5 per stratum from Exp A)
    rng_d = np.random.default_rng(SEEDS["exp_d_interp_25"])
    d_parts = []
    for label, _, _ in strata_defs:
        sub = exp_a_df[exp_a_df["stratum"] == label].sort_values("min_pairwise_distance_mm").reset_index(drop=True)
        bins = np.array_split(np.arange(len(sub)), 5)
        picked = [int(rng_d.choice(b)) for b in bins]
        d_parts.append(sub.iloc[picked])
    exp_d_df = pd.concat(d_parts, ignore_index=True)
    exp_d_df.to_csv(STAGE2_DIR / "configs" / "exp_d_selected_25.csv", index=False)

    # 3. Experiment F: 1,000 held-out test configs + original 100-row reproduction candidate sets
    rng_f = np.random.default_rng(SEEDS["exp_f_random_1000"])
    f_idx = rng_f.choice(len(test_df), size=1000, replace=False)
    exp_f_df = test_df.iloc[np.sort(f_idx)].copy().reset_index(drop=True)

    # Compute original MLP predictions for Exp F
    mlp = joblib.load(model_path)
    X_f = exp_f_df[m_cols].to_numpy(dtype=float)
    pred_w_f = mlp.predict(X_f)
    pred_f_f = np.vstack([wolfram_to_fem_absolute_displacements_m(p.reshape(4, 2)).ravel() for p in pred_w_f])
    for i, col in enumerate([f"pred_w{k}_d{ax}_m" for k in range(1, 5) for ax in ("x", "y")]):
        exp_f_df[col] = pred_w_f[:, i]
    for i, col in enumerate([f"pred_f{k}_d{ax}_m" for k in range(1, 5) for ax in ("x", "y")]):
        exp_f_df[col] = pred_f_f[:, i]
    exp_f_df.to_csv(STAGE2_DIR / "configs" / "exp_f_selected_1000.csv", index=False)

    # Candidate 100-config reproduction IDs
    df300 = pd.read_csv(export_300_path)
    repro_candidates = {
        "test_split_first_100": [int(x) for x in split.test_sample_ids[:100]],
        "rng42_full_dataset_100": [int(x) for x in np.random.default_rng(42).choice(ds.sample_ids, size=100, replace=False)],
        "export_300_first_100": [int(x) for x in df300["sample_id"].iloc[:100]],
    }
    (STAGE2_DIR / "configs" / "exp_f_repro_100_candidates.json").write_text(
        json.dumps(repro_candidates, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Experiment G: 100 configs from Exp F + Gaussian noise + common-mode bias
    rng_g = np.random.default_rng(SEEDS["exp_g_noise_100"])
    g_sub_idx = np.sort(rng_g.choice(len(exp_f_df), size=100, replace=False))
    exp_g_base = exp_f_df.iloc[g_sub_idx].copy().reset_index(drop=True)
    exp_g_base.to_csv(STAGE2_DIR / "configs" / "exp_g_selected_100.csv", index=False)

    noise_rows: list[dict[str, Any]] = []
    for _, r in exp_g_base.iterrows():
        sid = int(r["sample_id"])
        clean_min = r[m_cols].to_numpy(dtype=float).reshape(3, 2)
        for sigma_um in [5.0, 10.0, 25.0, 50.0]:
            sigma_m = sigma_um * 1.0e-6
            for rep in range(1, 4):
                noisy_raw = clean_min + rng_g.normal(0.0, sigma_m, size=(3, 2))
                # Apply original preprocessing: canonical polar-angle sort
                noisy_sorted = sort_points_by_polar_angle(noisy_raw)
                pred_w = mlp.predict(noisy_sorted.reshape(1, 6))[0].reshape(4, 2)
                pred_f = wolfram_to_fem_absolute_displacements_m(pred_w)
                rec = {"sample_id": sid, "sigma_um": sigma_um, "rep": rep, "bias_x_um": 0.0, "bias_y_um": 0.0}
                for k in range(1, 4):
                    rec[f"noisy_min{k}_x_m"] = float(noisy_sorted[k - 1, 0])
                    rec[f"noisy_min{k}_y_m"] = float(noisy_sorted[k - 1, 1])
                for k in range(1, 5):
                    rec[f"pred_w{k}_dx_m"] = float(pred_w[k - 1, 0])
                    rec[f"pred_w{k}_dy_m"] = float(pred_w[k - 1, 1])
                    rec[f"pred_f{k}_dx_m"] = float(pred_f[k - 1, 0])
                    rec[f"pred_f{k}_dy_m"] = float(pred_f[k - 1, 1])
                noise_rows.append(rec)

    pd.DataFrame(noise_rows).to_csv(STAGE2_DIR / "configs" / "exp_g_noise_realizations.csv", index=False)

    bias_rows: list[dict[str, Any]] = []
    for _, r in exp_g_base.iterrows():
        sid = int(r["sample_id"])
        clean_min = r[m_cols].to_numpy(dtype=float).reshape(3, 2)
        for bias_um in [10.0, 25.0]:
            b_m = bias_um * 1.0e-6
            shifted_raw = clean_min + np.array([b_m, b_m], dtype=float)
            shifted_sorted = sort_points_by_polar_angle(shifted_raw)
            pred_w = mlp.predict(shifted_sorted.reshape(1, 6))[0].reshape(4, 2)
            pred_f = wolfram_to_fem_absolute_displacements_m(pred_w)
            rec = {"sample_id": sid, "sigma_um": 0.0, "rep": 0, "bias_x_um": bias_um, "bias_y_um": bias_um}
            for k in range(1, 4):
                rec[f"noisy_min{k}_x_m"] = float(shifted_sorted[k - 1, 0])
                rec[f"noisy_min{k}_y_m"] = float(shifted_sorted[k - 1, 1])
            for k in range(1, 5):
                rec[f"pred_w{k}_dx_m"] = float(pred_w[k - 1, 0])
                rec[f"pred_w{k}_dy_m"] = float(pred_w[k - 1, 1])
                rec[f"pred_f{k}_dx_m"] = float(pred_f[k - 1, 0])
                rec[f"pred_f{k}_dy_m"] = float(pred_f[k - 1, 1])
            bias_rows.append(rec)

    pd.DataFrame(bias_rows).to_csv(STAGE2_DIR / "configs" / "exp_g_common_mode_bias.csv", index=False)

    # 5. Experiment H: 1,000 independent uniform [-500, 500] um geometries
    rng_h = np.random.default_rng(SEEDS["exp_h_acceptance_1000"])
    w_samples = rng_h.uniform(-500.0e-6, 500.0e-6, size=(1000, 4, 2))
    h_rows = []
    for idx in range(1000):
        w = w_samples[idx]
        f = wolfram_to_fem_absolute_displacements_m(w)
        rec = {"proposal_id": idx + 1, "seed": SEEDS["exp_h_acceptance_1000"]}
        for k in range(1, 5):
            rec[f"w{k}_dx_m"] = float(w[k - 1, 0])
            rec[f"w{k}_dy_m"] = float(w[k - 1, 1])
        for k in range(1, 5):
            rec[f"f{k}_dx_m"] = float(f[k - 1, 0])
            rec[f"f{k}_dy_m"] = float(f[k - 1, 1])
        h_rows.append(rec)
    pd.DataFrame(h_rows).to_csv(STAGE2_DIR / "configs" / "exp_h_proposed_1000.csv", index=False)

    print("Selected configurations saved successfully:")
    print(f"  Exp A (stratified 200): {exp_a_path}")
    print(f"  Exp D (interp 25): {STAGE2_DIR / 'configs' / 'exp_d_selected_25.csv'}")
    print(f"  Exp F (forward 1000): {STAGE2_DIR / 'configs' / 'exp_f_selected_1000.csv'}")
    print(f"  Exp G (100 base, {len(noise_rows)} noise, {len(bias_rows)} bias)")
    print(f"  Exp H (1000 proposed): {STAGE2_DIR / 'configs' / 'exp_h_proposed_1000.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
