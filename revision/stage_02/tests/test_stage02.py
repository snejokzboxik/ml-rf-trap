"""Unit and integration tests for Stage 2 FEM validation infrastructure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

STAGE2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_DIR.parent.parent
sys.path.insert(0, str(STAGE2_DIR / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from checkpoint_db import CheckpointDB, make_task_key  # noqa: E402
from fem_core import evaluate_fem_configuration, match_minima_optimal  # noqa: E402
from rf_trap_forward.inverse_training import load_inverse_dataset, split_inverse_dataset  # noqa: E402


def test_task_key_uniqueness() -> None:
    keys = {
        make_task_key("exp_b", 101, 0.10, "in_phase", 0.0, 0, "none"),
        make_task_key("exp_b", 101, 0.05, "in_phase", 0.0, 0, "none"),
        make_task_key("exp_b", 101, 0.10, "opposite_phase", 0.0, 0, "none"),
        make_task_key("exp_g", 101, 0.10, "in_phase", 5.0, 1, "mlp_51974"),
        make_task_key("exp_g", 101, 0.10, "in_phase", 5.0, 2, "mlp_51974"),
        make_task_key("exp_g", 101, 0.10, "in_phase", 10.0, 1, "mlp_51974"),
    }
    assert len(keys) == 6


def test_checkpoint_db_lifecycle_and_recovery(tmp_path: Path) -> None:
    db_file = tmp_path / "test_ckpt.sqlite"
    tasks = [
        {
            "experiment_id": "exp_test",
            "config_id": i,
            "mesh_mm": 0.10,
            "drive_mode": "in_phase",
            "payload": {"val": i},
            "max_retries": 2,
        }
        for i in range(1, 5)
    ]
    with CheckpointDB(db_file) as db:
        assert db.register_tasks(tasks) == 4
        # Re-registering same tasks must insert zero duplicates
        assert db.register_tasks(tasks) == 0

        k1 = make_task_key("exp_test", 1, 0.10, "in_phase", 0.0, 0, "none")
        k2 = make_task_key("exp_test", 2, 0.10, "in_phase", 0.0, 0, "none")
        k3 = make_task_key("exp_test", 3, 0.10, "in_phase", 0.0, 0, "none")

        db.mark_running(k1, worker_pid=1001)
        db.save_completed(k1, {"status": "accepted"}, runtime_seconds=1.2)

        db.mark_running(k2, worker_pid=1002)  # simulate crash while running

        db.mark_running(k3, worker_pid=1003)
        st = db.save_failed(k3, "SimError", "first fail")
        assert st == "pending_retry"

        # Simulate restart
        recovered = db.recover_interrupted("exp_test")
        assert recovered == 2  # k2 (running) and k3 (pending_retry)
        pending = db.fetch_pending("exp_test")
        pending_ids = {int(t["config_id"]) for t in pending}
        assert pending_ids == {2, 3, 4}  # k1 completed is skipped

        # Permanent failure after max_retries=2
        db.mark_running(k3, worker_pid=1004)
        st2 = db.save_failed(k3, "SimError", "second fail")
        assert st2 == "failed"

        # Explicit retry_failed resets k3
        assert db.retry_failed("exp_test") == 1
        assert len(db.fetch_pending("exp_test")) == 3

        prog_path = tmp_path / "prog.json"
        prog = db.export_progress_json(prog_path, active_workers=2, session_elapsed_s=5.0, session_completed_count=1)
        assert prog["overall"]["completed"] == 1
        assert prog_path.is_file()


def test_optimal_permutation_matching() -> None:
    pts_a = np.array([[0.001, 0.004], [-0.003, -0.002], [0.002, -0.002]], dtype=float)
    # Permute order and shift slightly by (1 um, 0)
    pts_b = pts_a[[2, 0, 1]] + np.array([1.0e-6, 0.0])
    m = match_minima_optimal(pts_a, pts_b)
    assert np.isclose(m["mean_um"], 1.0, atol=1e-9)
    assert np.isclose(m["max_um"], 1.0, atol=1e-9)
    assert m["col_indices"] == [1, 2, 0]


def test_deterministic_selection_and_no_train_leakage() -> None:
    ds_path = REPO_ROOT / "validation_results" / "generated_dataset_merged_51974" / "synthetic_clean_ml.csv"
    ds = load_inverse_dataset(ds_path)
    split = split_inverse_dataset(ds, test_size=0.2, random_state=42)
    train_ids = set(int(x) for x in split.train_sample_ids)
    test_ids = set(int(x) for x in split.test_sample_ids)

    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv")
    exp_f = pd.read_csv(STAGE2_DIR / "configs" / "exp_f_selected_1000.csv")
    exp_g = pd.read_csv(STAGE2_DIR / "configs" / "exp_g_selected_100.csv")

    assert len(exp_a) == 200 and exp_a["sample_id"].nunique() == 200
    assert len(exp_f) == 1000 and exp_f["sample_id"].nunique() == 1000
    assert len(exp_g) == 100 and exp_g["sample_id"].nunique() == 100

    a_ids = set(int(x) for x in exp_a["sample_id"])
    f_ids = set(int(x) for x in exp_f["sample_id"])
    g_ids = set(int(x) for x in exp_g["sample_id"])

    assert a_ids.issubset(test_ids) and a_ids.isdisjoint(train_ids)
    assert f_ids.issubset(test_ids) and f_ids.isdisjoint(train_ids)
    assert g_ids.issubset(f_ids)

    # Check 40 per stratum in Exp A
    counts = exp_a["stratum"].value_counts()
    assert all(c == 40 for c in counts.values)


def test_fem_core_reproduces_historical_row0() -> None:
    row0 = pd.read_csv(REPO_ROOT / "validation_results" / "article_fem_sample_51974" / "synthetic_clean_ml_row0.csv").iloc[0]
    fem = [[float(row0[f"f{k}_dx_m"]), float(row0[f"f{k}_dy_m"])] for k in range(1, 5)]
    orig = np.array([[float(row0[f"min{k}_x_m"]), float(row0[f"min{k}_y_m"])] for k in range(1, 4)])
    res = evaluate_fem_configuration(
        fem,
        central_mesh_size_mm=0.50,
        electrode_boundary_mesh_size_mm=0.50,
        outer_mesh_size_mm=2.0,
        mesh_size_min_m=250.0e-6,
        mesh_size_max_m=2.0e-3,
        keep_gmsh_alive=True,
    )
    assert res["ok"] is True
    assert res["node_count"] == 3996
    assert res["triangle_count"] == 7384
    m = match_minima_optimal(orig, np.array(res["in_phase"]["minima_m"]))
    assert m["max_um"] < 1.0e-5


def test_exported_datasets_provenance_and_figures() -> None:
    # Crash recovery proof
    cr = json.loads((STAGE2_DIR / "logs" / "crash_recovery_test.json").read_text(encoding="utf-8"))
    assert cr["resume_passed"] is True

    # Core result datasets and row counts
    df_b = pd.read_parquet(STAGE2_DIR / "results" / "mesh_convergence" / "mesh_convergence_200.parquet")
    assert len(df_b) == 200
    assert (df_b["h100_status"] == "accepted").all()
    assert (df_b["h050_status"] == "accepted").all()
    assert (df_b["h025_status"] == "accepted").all()

    df_c = pd.read_parquet(STAGE2_DIR / "results" / "fine_mesh_validation" / "fine_mesh_10.parquet")
    assert len(df_c) == 10
    assert (df_c["h0125_status"] == "accepted").all()

    df_f = pd.read_parquet(STAGE2_DIR / "results" / "forward_consistency" / "forward_consistency_1000.parquet")
    assert len(df_f) == 1000

    df_h = pd.read_parquet(STAGE2_DIR / "results" / "acceptance_rate" / "acceptance_rate_1000.parquet")
    assert len(df_h) == 1000

    df_g = pd.read_parquet(STAGE2_DIR / "results" / "noisy_forward_consistency" / "noisy_forward_all.parquet")
    assert len(df_g) == 1500

    df_i = pd.read_parquet(STAGE2_DIR / "results" / "additional_observables" / "additional_observables_200.parquet")
    assert len(df_i) == 200

    # Provenance invariants across all 4 source seeds
    df_p = pd.read_csv(STAGE2_DIR / "results" / "mesh_provenance" / "provenance_30_results.csv")
    hist = df_p[df_p["mesh_setting"] == "hist_2ad37a6"]
    assert len(hist) == 30
    assert float(hist["disc_vs_stored_max_um"].max()) < 1.0e-5

    # All 13 PDF and PNG figures present and non-empty
    for i in range(1, 14):
        pdfs = list((STAGE2_DIR / "figures").glob(f"fig{i:02d}_*.pdf"))
        pngs = list((STAGE2_DIR / "figures").glob(f"fig{i:02d}_*.png"))
        assert len(pdfs) == 1 and pdfs[0].stat().st_size > 1000
        assert len(pngs) == 1 and pngs[0].stat().st_size > 1000
