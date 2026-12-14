"""Stage 3 dataset, polar-Hessian alignment, ML recalculation, bootstrap, and invariance tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

STAGE3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_DIR.parent.parent
sys.path.insert(0, str(STAGE3_DIR / "scripts"))

from stage3_common import (  # noqa: E402
    F_TARGET_COLS,
    STAGE3_DIR as S3D,
    W_TARGET_COLS,
    compute_component_metrics,
    compute_regression_metrics,
    config_losses,
    f_to_w,
    paired_bootstrap,
    sha256_file,
    sort_in_phase_minima,
    w_to_f,
)


def test_w_to_f_transform_and_roundtrip():
    rng = np.random.default_rng(7)
    w = rng.normal(scale=2.0e-4, size=(13, 8))
    f = w_to_f(w)
    assert f.shape == (13, 8)
    assert np.allclose(f_to_w(f), w, rtol=0, atol=1e-16)
    # Single-sample check: F1 = -W3, F2 = -W1, F3 = -W4, F4 = -W2
    ex = np.arange(8, dtype=float)
    assert w_to_f(ex).tolist() == [-4.0, -5.0, -0.0, -1.0, -6.0, -7.0, -2.0, -3.0]


def test_selection_disjoint_and_deterministic():
    sel_path = STAGE3_DIR / "configs" / "selected_5000.csv"
    assert sel_path.exists()
    sel = pd.read_csv(sel_path)
    assert len(sel) == 5000
    assert sel["sample_id"].is_unique
    tr = set(sel.loc[sel["split"] == "train", "sample_id"])
    te = set(sel.loc[sel["split"] == "test", "sample_id"])
    assert len(tr) == 4000
    assert len(te) == 1000
    assert len(tr & te) == 0


def test_metrics_and_bootstrap_exactness():
    y = np.zeros((2, 8), dtype=float)
    p = np.zeros_like(y)
    p[0, :] = np.tile([3.0, 4.0], 4) * 1.0e-6
    m = compute_regression_metrics(y, p)
    assert m["coordinate_mae_um"] == pytest.approx(1.75)
    assert m["coordinate_rmse_um"] == pytest.approx(2.5)
    assert m["mean_position_error_um"] == pytest.approx(2.5)
    assert m["max_position_error_um"] == pytest.approx(5.0)
    assert m["max_coordinate_error_um"] == pytest.approx(4.0)

    # Paired bootstrap RMSE = sqrt(mean(MSE)) invariant
    loss = np.zeros((2, 2, 3), dtype=float)
    loss[1, 0, :] = [10.0, 100.0, 20.0]
    loss[:, 1, :] = loss[:, 0, :]
    b = paired_bootstrap(loss, n_resamples=500, seed=11, batch=17)
    assert np.array_equal(b[:, 0], b[:, 1])
    ix = b[:, 0, 0] == 5.0
    assert np.allclose(b[ix, 0, 1], np.sqrt(50.0))


def test_pilot_and_crash_recovery_records():
    pilot_json = STAGE3_DIR / "logs" / "pilot_validation.json"
    crash_json = STAGE3_DIR / "logs" / "crash_recovery_test.json"
    if not pilot_json.exists() or not crash_json.exists():
        pytest.skip("Pilot logs not yet generated.")
    p = json.loads(pilot_json.read_text(encoding="utf-8"))
    c = json.loads(crash_json.read_text(encoding="utf-8"))
    assert p["max_in_phase_diff_vs_stage2_um"] < 1.0e-6
    assert p["max_opp_phase_diff_vs_stage2_um"] < 1.0e-6
    assert p["max_polar_aligned_hessian_rel_error"] < 1.0e-10
    assert p["max_serial_vs_parallel_diff_um"] < 1.0e-9
    assert c["resume_passed"] is True
    assert c["duplicate_register_inserted"] == 0
    assert c["post_resume_summary"]["completed"] == 12


def test_frozen_dataset_and_manifest_if_present():
    pq = STAGE3_DIR / "datasets" / "extended_observables_5000.parquet"
    mf = STAGE3_DIR / "datasets" / "dataset_manifest.json"
    if not pq.exists() or not mf.exists():
        pytest.skip("Frozen dataset not yet exported.")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    assert sha256_file(pq) == manifest["dataset_parquet_sha256"]
    df = pd.read_parquet(pq)
    assert len(df) == 5000
    assert df["sample_id"].is_unique
    tr = set(df.loc[df["split"] == "train", "sample_id"])
    te = set(df.loc[df["split"] == "test", "sample_id"])
    assert len(tr & te) == 0

    v = df.loc[df["valid_all_features"] == True]  # noqa: E712
    assert len(v) > 4900
    # Verify polar sorting on recalculated in-phase minima
    pts = v[["in_min1_x_m", "in_min1_y_m", "in_min2_x_m", "in_min2_y_m", "in_min3_x_m", "in_min3_y_m"]].to_numpy()
    assert np.allclose(sort_in_phase_minima(pts), pts, rtol=0, atol=1e-15)
    # Verify Hessian eigenvalue positivity and alignment trace == hess_xx + hess_yy
    for prefix in ("in_min1", "in_min2", "in_min3", "opp_min"):
        tr_h = v[f"{prefix}_hess_xx"] + v[f"{prefix}_hess_yy"]
        tr_e = v[f"{prefix}_eig1"] + v[f"{prefix}_eig2"]
        assert np.allclose(tr_h, tr_e, rtol=1e-9, atol=1e-9)
        assert (v[f"{prefix}_eig1"] > 0).all()
        assert (v[f"{prefix}_eig2"] >= v[f"{prefix}_eig1"] - 1e-9).all()


def test_ml_predictions_bootstrap_and_figures_if_present():
    ps_csv = STAGE3_DIR / "results" / "feature_comparison" / "per_seed_metrics.csv"
    boot_csv = STAGE3_DIR / "results" / "bootstrap" / "paired_bootstrap_comparisons.csv"
    fig_mf = STAGE3_DIR / "tables" / "figure_manifest.csv"
    if not (ps_csv.exists() and boot_csv.exists() and fig_mf.exists()):
        pytest.skip("ML/Stats/Figures not yet generated.")

    ps = pd.read_csv(ps_csv)
    for row in ps.to_dict(orient="records"):
        npz = np.load(REPO_ROOT / row["pred_path"])
        y = npz["truth_w_m"]
        p = npz["prediction_w_m"]
        assert row["coordinate_mae_um"] == pytest.approx(mean_absolute_error(y, p) * 1e6, rel=1e-9)
        assert row["coordinate_rmse_um"] == pytest.approx(np.sqrt(mean_squared_error(y, p)) * 1e6, rel=1e-9)
        r2_ref = float(np.mean(r2_score(y, p, multioutput="raw_values")))
        assert row["mean_component_r2"] == pytest.approx(r2_ref, rel=1e-8)

    # Verify figures exist and are non-empty
    mf = pd.read_csv(fig_mf)
    for stem in mf["stem"]:
        for ext in (".pdf", ".png", ".csv"):
            fp = STAGE3_DIR / "figures" / f"{stem}{ext}"
            assert fp.exists() and fp.stat().st_size > 100


def test_reports_exist_and_original_files_untouched():
    for rname in (
        "README.md",
        "REPORT.md",
        "FEM_REPORT.md",
        "ML_REPORT.md",
        "STATISTICAL_REPORT.md",
        "PERFORMANCE_REPORT.md",
    ):
        rp = STAGE3_DIR / rname
        assert rp.exists() and rp.stat().st_size > 500, f"Missing or tiny report: {rname}"

    import shutil

    # Verify original source CSV checksum unchanged
    manifest = json.loads((STAGE3_DIR / "datasets" / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert sha256_file(REPO_ROOT / manifest["source_csv"]) == manifest["source_csv_sha256"]

    git_exe = shutil.which("git")
    if git_exe and (REPO_ROOT / ".git").exists():
        diff_out = subprocess.check_output(
            [git_exe, "diff", "82f40fac4970bdf0b52d0246bc137ae1ea33fc6a", "--", "src/", "validation_results/", "revision/stage_02/"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        assert diff_out == "", f"Untouched paths modified:\n{diff_out}"
