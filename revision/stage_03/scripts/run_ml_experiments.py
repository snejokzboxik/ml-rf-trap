"""Resumable Stage 3 machine-learning campaign: primary feature sets, baselines, HP check, and learning curves."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from stage3_common import (  # noqa: E402
    FEATURE_SETS,
    IN_EIG_COLS,
    MICROMETRES_PER_METRE,
    OPP_EIG_COLS,
    OPP_POS_COLS,
    ORIG_MLP_JOBLIB,
    RECALC_IN_COLS,
    STAGE3_DIR,
    W_TARGET_COLS,
    build_stage3_estimator,
    compute_regression_metrics,
    csv_out,
    json_out,
    npz_out,
    sha256_file,
)


PRIMARY_SEEDS = [42, 159301, 159302, 159303, 159304]

# Fixed 6 MLP candidates matching Stage 1 configs/search_candidates.json
STAGE1_MLP_CANDIDATES: list[dict[str, Any]] = [
    {"regressor__regressor__hidden_layer_sizes": (128, 64), "regressor__regressor__alpha": 1.0e-4, "regressor__regressor__learning_rate_init": 1.0e-3, "regressor__regressor__batch_size": 32},
    {"regressor__regressor__hidden_layer_sizes": (128, 64), "regressor__regressor__alpha": 1.0e-3, "regressor__regressor__learning_rate_init": 1.0e-3, "regressor__regressor__batch_size": 128},
    {"regressor__regressor__hidden_layer_sizes": (64, 64), "regressor__regressor__alpha": 1.0e-4, "regressor__regressor__learning_rate_init": 1.0e-3, "regressor__regressor__batch_size": 64},
    {"regressor__regressor__hidden_layer_sizes": (256, 128), "regressor__regressor__alpha": 1.0e-4, "regressor__regressor__learning_rate_init": 1.0e-3, "regressor__regressor__batch_size": 128},
    {"regressor__regressor__hidden_layer_sizes": (128, 128, 64), "regressor__regressor__alpha": 1.0e-3, "regressor__regressor__learning_rate_init": 5.0e-4, "regressor__regressor__batch_size": 128},
    {"regressor__regressor__hidden_layer_sizes": (128, 64), "regressor__regressor__alpha": 1.0e-2, "regressor__regressor__learning_rate_init": 3.0e-3, "regressor__regressor__batch_size": 64},
]


class MLCheckpointDB:
    """SQLite checkpoint store tracking dataset checksum, features, seed, and prediction locations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        self.conn.row_factory = sqlite3.Row
        with self.conn:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ml_runs (
                    run_key TEXT PRIMARY KEY,
                    dataset_sha256 TEXT NOT NULL,
                    experiment TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    feature_set TEXT NOT NULL,
                    n_train INTEGER NOT NULL,
                    seed INTEGER NOT NULL,
                    hyperparams_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    runtime_seconds REAL,
                    pred_path TEXT,
                    model_path TEXT,
                    metrics_json TEXT,
                    finished_at TEXT
                );
                """
            )

    def close(self) -> None:
        self.conn.close()

    def is_done(self, run_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM ml_runs WHERE run_key = ? AND status = 'completed';",
            (run_key,),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["metrics"] = json.loads(d["metrics_json"])
        return d

    def save_run(
        self,
        *,
        run_key: str,
        dataset_sha256: str,
        experiment: str,
        model_family: str,
        feature_set: str,
        n_train: int,
        seed: int,
        hyperparams: dict[str, Any],
        runtime_seconds: float,
        pred_path: str,
        model_path: str,
        metrics: dict[str, float],
    ) -> None:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO ml_runs (
                    run_key, dataset_sha256, experiment, model_family, feature_set,
                    n_train, seed, hyperparams_json, status, runtime_seconds,
                    pred_path, model_path, metrics_json, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?);
                """,
                (
                    run_key,
                    dataset_sha256,
                    experiment,
                    model_family,
                    feature_set,
                    int(n_train),
                    int(seed),
                    json.dumps(hyperparams, default=str),
                    float(runtime_seconds),
                    pred_path,
                    model_path,
                    json.dumps(metrics),
                    now,
                ),
            )


def extract_feature_matrix(df: pd.DataFrame, feature_set: str) -> np.ndarray:
    """Build exact feature matrix X for a named feature set without NaNs."""
    if feature_set == "feat16_log":
        cols = list(RECALC_IN_COLS + OPP_POS_COLS)
        X_pos = df[cols].to_numpy(dtype=float)
        in_e = np.log10(np.maximum(df[list(IN_EIG_COLS)].to_numpy(dtype=float), 1.0e-12))
        opp_e = np.log10(np.maximum(df[list(OPP_EIG_COLS)].to_numpy(dtype=float), 1.0e-12))
        return np.hstack([X_pos, in_e, opp_e])
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set: {feature_set}")
    return df[list(FEATURE_SETS[feature_set])].to_numpy(dtype=float)


def run_single_fit(
    *,
    db: MLCheckpointDB,
    dataset_sha: str,
    experiment: str,
    model_family: str,
    feature_set: str,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    seed: int,
    params: dict[str, Any] | None = None,
    rf_n_jobs: int = 4,
    save_model: bool = True,
) -> dict[str, Any]:
    tag = params.get("_tag", "default") if params else "default"
    clean_params = {k: v for k, v in (params or {}).items() if k != "_tag"}
    run_key = f"{dataset_sha[:12]}|{experiment}|{model_family}|{feature_set}|n={len(tr_df)}|seed={seed}|{tag}"
    existing = db.is_done(run_key)
    if existing is not None and Path(STAGE3_DIR.parent.parent / existing["pred_path"]).exists():
        return existing["metrics"] | {"run_key": run_key, "pred_path": existing["pred_path"], "model_path": existing["model_path"], "fit_runtime_s": existing["runtime_seconds"]}

    X_tr = extract_feature_matrix(tr_df, feature_set)
    X_te = extract_feature_matrix(te_df, feature_set)
    y_tr = tr_df[list(W_TARGET_COLS)].to_numpy(dtype=float)
    y_te = te_df[list(W_TARGET_COLS)].to_numpy(dtype=float)

    est = build_stage3_estimator(model_family, random_state=seed, params=clean_params, rf_n_jobs=rf_n_jobs)
    t0 = time.perf_counter()
    est.fit(X_tr, y_tr)
    rt = time.perf_counter() - t0
    pred = np.asarray(est.predict(X_te), dtype=float)
    metrics = compute_regression_metrics(y_te, pred)
    metrics["fit_runtime_s"] = float(rt)

    out_dir = STAGE3_DIR / "results" / ("learning_curves" if experiment == "learning_curve" else "feature_comparison") / "predictions"
    pred_file = out_dir / f"{experiment}__{model_family}__{feature_set}__n{len(tr_df)}__s{seed}__{tag}.npz"
    npz_out(
        pred_file,
        sample_id=te_df["sample_id"].to_numpy(dtype=np.int64),
        row_index=te_df["original_row_index"].to_numpy(dtype=np.int64),
        truth_w_m=y_te,
        prediction_w_m=pred,
        residual_w_um=MICROMETRES_PER_METRE * (pred - y_te),
    )

    model_rel = ""
    if save_model:
        mdir = STAGE3_DIR / "checkpoints" / "models"
        mdir.mkdir(parents=True, exist_ok=True)
        mpath = mdir / f"{experiment}__{model_family}__{feature_set}__n{len(tr_df)}__s{seed}__{tag}.joblib"
        joblib.dump(est, mpath, compress=3)
        model_rel = str(mpath.relative_to(STAGE3_DIR.parent.parent).as_posix())

    pred_rel = str(pred_file.relative_to(STAGE3_DIR.parent.parent).as_posix())
    db.save_run(
        run_key=run_key,
        dataset_sha256=dataset_sha,
        experiment=experiment,
        model_family=model_family,
        feature_set=feature_set,
        n_train=len(tr_df),
        seed=seed,
        hyperparams=clean_params,
        runtime_seconds=rt,
        pred_path=pred_rel,
        model_path=model_rel,
        metrics=metrics,
    )
    return metrics | {"run_key": run_key, "pred_path": pred_rel, "model_path": model_rel, "fit_runtime_s": rt}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 ML feature comparison, HP check, and learning curves.")
    parser.add_argument("--dataset", type=Path, default=STAGE3_DIR / "datasets" / "extended_observables_5000.parquet")
    parser.add_argument("--db", type=Path, default=STAGE3_DIR / "checkpoints" / "stage03_ml.sqlite")
    parser.add_argument("--skip-hp-search", action="store_true")
    parser.add_argument("--skip-learning-curves", action="store_true")
    parser.add_argument("--rf-jobs", type=int, default=4)
    args = parser.parse_args(argv)

    dataset_sha = sha256_file(args.dataset)
    df = pd.read_parquet(args.dataset)

    # Strict paired valid cohort
    valid_df = df.loc[df["valid_all_features"] == True].copy()  # noqa: E712
    tr_df = valid_df.loc[valid_df["split"] == "train"].sort_values("sample_id").reset_index(drop=True)
    te_df = valid_df.loc[valid_df["split"] == "test"].sort_values("sample_id").reset_index(drop=True)

    assert len(set(tr_df["sample_id"]) & set(te_df["sample_id"])) == 0, "Train/test sample_id overlap!"
    excluded_train = int((df["split"] == "train").sum() - len(tr_df))
    excluded_test = int((df["split"] == "test").sum() - len(te_df))
    print(f"Loaded dataset SHA={dataset_sha[:12]} | valid train={len(tr_df)} (excl={excluded_train}), valid test={len(te_df)} (excl={excluded_test})")

    db = MLCheckpointDB(args.db)
    summary_rows: list[dict[str, Any]] = []

    try:
        # 1. Historical full-dataset saved MLP-6 reference (read-only)
        orig_mlp = joblib.load(ORIG_MLP_JOBLIB)
        y_te = te_df[list(W_TARGET_COLS)].to_numpy(dtype=float)
        for label, fset in (("MLP-6-orig-full-h0500", "feat6_hist"), ("MLP-6-orig-full-h0100", "feat6")):
            X_te_orig = extract_feature_matrix(te_df, fset)
            pred_o = np.asarray(orig_mlp.predict(X_te_orig), dtype=float)
            m_o = compute_regression_metrics(y_te, pred_o)
            p_file = STAGE3_DIR / "results" / "reproduction" / f"{label}_predictions.npz"
            npz_out(
                p_file,
                sample_id=te_df["sample_id"].to_numpy(dtype=np.int64),
                row_index=te_df["original_row_index"].to_numpy(dtype=np.int64),
                truth_w_m=y_te,
                prediction_w_m=pred_o,
                residual_w_um=MICROMETRES_PER_METRE * (pred_o - y_te),
            )
            summary_rows.append({"experiment": "reference", "model_label": label, "model_family": "mlp_orig_41579", "feature_set": fset, "seed": 42, "n_train": 41579, **m_o, "pred_path": str(p_file.relative_to(STAGE3_DIR.parent.parent).as_posix())})
            print(f"[REF] {label}: MAE={m_o['coordinate_mae_um']:.3f} um | RMSE={m_o['coordinate_rmse_um']:.3f} um")

        # 2. Primary MLP comparison (5 seeds) across feat6, feat8, feat10, feat16, feat16_log, feat6_hist
        mlp_labels = {
            "feat6": "MLP-6",
            "feat8": "MLP-8",
            "feat10": "MLP-10",
            "feat16": "MLP-16",
            "feat16_log": "MLP-16-log",
            "feat6_hist": "MLP-6-hist-500",
        }
        for fset, label in mlp_labels.items():
            for seed in PRIMARY_SEEDS:
                res = run_single_fit(
                    db=db,
                    dataset_sha=dataset_sha,
                    experiment="primary",
                    model_family="mlp",
                    feature_set=fset,
                    tr_df=tr_df,
                    te_df=te_df,
                    seed=seed,
                    save_model=True,
                )
                summary_rows.append({"experiment": "primary", "model_label": label, "model_family": "mlp", "feature_set": fset, "seed": seed, "n_train": len(tr_df), **res})
                print(f"[{label} s={seed}] MAE={res['coordinate_mae_um']:.3f} | RMSE={res['coordinate_rmse_um']:.3f} | R2={res['mean_component_r2']:.4f} ({res['fit_runtime_s']:.1f}s)")

        # 3. Ridge & Random Forest baselines across feat6, feat8, feat10, feat16
        for fset, suf in (("feat6", "6"), ("feat8", "8"), ("feat10", "10"), ("feat16", "16")):
            res_r = run_single_fit(
                db=db, dataset_sha=dataset_sha, experiment="baseline", model_family="ridge",
                feature_set=fset, tr_df=tr_df, te_df=te_df, seed=42, save_model=True,
            )
            summary_rows.append({"experiment": "baseline", "model_label": f"Ridge-{suf}", "model_family": "ridge", "feature_set": fset, "seed": 42, "n_train": len(tr_df), **res_r})
            for seed in PRIMARY_SEEDS:
                res_rf = run_single_fit(
                    db=db, dataset_sha=dataset_sha, experiment="baseline", model_family="random_forest",
                    feature_set=fset, tr_df=tr_df, te_df=te_df, seed=seed, rf_n_jobs=args.rf_jobs, save_model=(seed == 42),
                )
                summary_rows.append({"experiment": "baseline", "model_label": f"RF-{suf}", "model_family": "random_forest", "feature_set": fset, "seed": seed, "n_train": len(tr_df), **res_rf})

        # 4. Modest training-only hyperparameter check (Section 15)
        if not args.skip_hp_search:
            tr_idx = np.arange(len(tr_df))
            in_tr_idx, in_val_idx = train_test_split(tr_idx, test_size=0.2, random_state=159169, shuffle=True)
            in_tr_df = tr_df.iloc[in_tr_idx].reset_index(drop=True)
            in_val_df = tr_df.iloc[in_val_idx].reset_index(drop=True)
            assert len(set(in_tr_df["sample_id"]) & set(te_df["sample_id"])) == 0
            assert len(set(in_val_df["sample_id"]) & set(te_df["sample_id"])) == 0

            hp_rows = []
            for fset, suf in (("feat6", "6"), ("feat8", "8"), ("feat10", "10"), ("feat16", "16")):
                best_cand_idx = -1
                best_val_mae = float("inf")
                for c_idx, cand in enumerate(STAGE1_MLP_CANDIDATES):
                    c_params = {**cand, "_tag": f"cand{c_idx}"}
                    res_val = run_single_fit(
                        db=db, dataset_sha=dataset_sha, experiment="hp_inner_val", model_family="mlp",
                        feature_set=fset, tr_df=in_tr_df, te_df=in_val_df, seed=42, params=c_params, save_model=False,
                    )
                    hp_rows.append({"feature_set": fset, "candidate_idx": c_idx, "params_json": json.dumps(cand), "inner_val_mae_um": res_val["coordinate_mae_um"], "inner_val_rmse_um": res_val["coordinate_rmse_um"]})
                    if res_val["coordinate_mae_um"] < best_val_mae:
                        best_val_mae = res_val["coordinate_mae_um"]
                        best_cand_idx = c_idx
                best_params = {**STAGE1_MLP_CANDIDATES[best_cand_idx], "_tag": f"opt_c{best_cand_idx}"}
                res_opt = run_single_fit(
                    db=db, dataset_sha=dataset_sha, experiment="hp_optimized_eval", model_family="mlp",
                    feature_set=fset, tr_df=tr_df, te_df=te_df, seed=42, params=best_params, save_model=True,
                )
                summary_rows.append({"experiment": "hp_optimized", "model_label": f"MLP-opt-{suf}", "model_family": "mlp_opt", "feature_set": fset, "seed": 42, "n_train": len(tr_df), "selected_candidate": best_cand_idx, **res_opt})
                print(f"[HP-OPT MLP-opt-{suf} cand={best_cand_idx}] MAE={res_opt['coordinate_mae_um']:.3f} | RMSE={res_opt['coordinate_rmse_um']:.3f}")
            csv_out(STAGE3_DIR / "results" / "feature_comparison" / "hp_search_inner_val.csv", hp_rows)

        # 5. Learning curves (Section 19): nested subsets N in {250, 500, 1000, 2000, 4000} x 3 seeds
        if not args.skip_learning_curves:
            lc_meta = json.loads((STAGE3_DIR / "configs" / "learning_curve_subsets.json").read_text(encoding="utf-8"))
            lc_rows = []
            tr_indexed = tr_df.set_index("sample_id")
            for s_str, size_map in lc_meta["subsets_by_seed_sample_ids"].items():
                lc_seed = int(s_str)
                for n_str, sid_list in size_map.items():
                    valid_sids = [sid for sid in sid_list if sid in tr_indexed.index]
                    sub_tr = tr_indexed.loc[valid_sids].reset_index()
                    for fset, suf in (("feat6", "6"), ("feat8", "8"), ("feat10", "10"), ("feat16", "16")):
                        res_lc = run_single_fit(
                            db=db, dataset_sha=dataset_sha, experiment="learning_curve", model_family="mlp",
                            feature_set=fset, tr_df=sub_tr, te_df=te_df, seed=lc_seed,
                            params={"_tag": f"lc_n{len(sub_tr)}"}, save_model=False,
                        )
                        lc_rows.append({
                            "model_label": f"MLP-{suf}",
                            "feature_set": fset,
                            "requested_n_train": int(n_str),
                            "actual_n_train": int(len(sub_tr)),
                            "seed": lc_seed,
                            **res_lc,
                        })
            lc_df = pd.DataFrame(lc_rows)
            csv_out(STAGE3_DIR / "results" / "learning_curves" / "learning_curves_per_run.csv", lc_df)
            lc_agg = (
                lc_df.groupby(["model_label", "feature_set", "requested_n_train"], as_index=False)
                .agg(
                    actual_n_train=("actual_n_train", "mean"),
                    n_seeds=("seed", "count"),
                    mae_mean_um=("coordinate_mae_um", "mean"),
                    mae_sd_um=("coordinate_mae_um", "std"),
                    rmse_mean_um=("coordinate_rmse_um", "mean"),
                    rmse_sd_um=("coordinate_rmse_um", "std"),
                    pos_err_mean_um=("mean_position_error_um", "mean"),
                    pos_err_sd_um=("mean_position_error_um", "std"),
                    r2_mean=("mean_component_r2", "mean"),
                )
                .sort_values(["requested_n_train", "model_label"])
            )
            csv_out(STAGE3_DIR / "results" / "learning_curves" / "learning_curves_summary.csv", lc_agg)
            csv_out(STAGE3_DIR / "tables" / "learning_curves_summary.csv", lc_agg)

        per_seed_df = pd.DataFrame(summary_rows)
        csv_out(STAGE3_DIR / "results" / "feature_comparison" / "per_seed_metrics.csv", per_seed_df)

        agg_df = (
            per_seed_df.groupby(["experiment", "model_label", "model_family", "feature_set", "n_train"], as_index=False)
            .agg(
                n_seeds=("seed", "count"),
                mae_mean_um=("coordinate_mae_um", "mean"),
                mae_sd_um=("coordinate_mae_um", "std"),
                rmse_mean_um=("coordinate_rmse_um", "mean"),
                rmse_sd_um=("coordinate_rmse_um", "std"),
                pos_mean_um=("mean_position_error_um", "mean"),
                pos_median_um=("median_position_error_um", "mean"),
                pos_p90_um=("p90_position_error_um", "mean"),
                pos_p95_um=("p95_position_error_um", "mean"),
                pos_p99_um=("p99_position_error_um", "mean"),
                pos_max_um=("max_position_error_um", "mean"),
                coord_max_um=("max_coordinate_error_um", "mean"),
                r2_mean=("mean_component_r2", "mean"),
                signed_bias_mean_um=("mean_signed_residual_um", "mean"),
                residual_sd_mean_um=("residual_sd_um", "mean"),
            )
        )
        csv_out(STAGE3_DIR / "results" / "feature_comparison" / "model_summary.csv", agg_df)
        csv_out(STAGE3_DIR / "tables" / "model_performance_summary.csv", agg_df)
        json_out(
            STAGE3_DIR / "results" / "feature_comparison" / "population_audit.json",
            {
                "dataset_sha256": dataset_sha,
                "valid_train_n": int(len(tr_df)),
                "valid_test_n": int(len(te_df)),
                "excluded_train_n": excluded_train,
                "excluded_test_n": excluded_test,
                "train_test_overlap": 0,
            },
        )
        print("Saved all Stage 3 ML experiment outputs cleanly.")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
