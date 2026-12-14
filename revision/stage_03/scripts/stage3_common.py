"""Shared numerical, ML, statistical, and atomic-I/O utilities for Stage 3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rf_trap_forward.dataset import sort_points_by_polar_angle

STAGE3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_DIR.parent.parent
DATA_CSV = REPO_ROOT / "validation_results" / "generated_dataset_merged_51974" / "synthetic_clean_ml.csv"
ORIG_MLP_JOBLIB = REPO_ROOT / "validation_results" / "inverse_baseline_merged_51974" / "models" / "mlp.joblib"

MICROMETRES_PER_METRE = 1.0e6

W_TARGET_COLS: tuple[str, ...] = (
    "w1_dx_m", "w1_dy_m",
    "w2_dx_m", "w2_dy_m",
    "w3_dx_m", "w3_dy_m",
    "w4_dx_m", "w4_dy_m",
)
F_TARGET_COLS: tuple[str, ...] = (
    "f1_dx_m", "f1_dy_m",
    "f2_dx_m", "f2_dy_m",
    "f3_dx_m", "f3_dy_m",
    "f4_dx_m", "f4_dy_m",
)
HIST_IN_COLS: tuple[str, ...] = (
    "hist_min1_x_m", "hist_min1_y_m",
    "hist_min2_x_m", "hist_min2_y_m",
    "hist_min3_x_m", "hist_min3_y_m",
)
RECALC_IN_COLS: tuple[str, ...] = (
    "in_min1_x_m", "in_min1_y_m",
    "in_min2_x_m", "in_min2_y_m",
    "in_min3_x_m", "in_min3_y_m",
)
OPP_POS_COLS: tuple[str, ...] = ("opp_min_x_m", "opp_min_y_m")
OPP_EIG_COLS: tuple[str, ...] = ("opp_min_eig1", "opp_min_eig2")
IN_EIG_COLS: tuple[str, ...] = (
    "in_min1_eig1", "in_min1_eig2",
    "in_min2_eig1", "in_min2_eig2",
    "in_min3_eig1", "in_min3_eig2",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "feat6": RECALC_IN_COLS,
    "feat8": RECALC_IN_COLS + OPP_POS_COLS,
    "feat10": RECALC_IN_COLS + OPP_POS_COLS + OPP_EIG_COLS,
    "feat16": RECALC_IN_COLS + OPP_POS_COLS + IN_EIG_COLS + OPP_EIG_COLS,
    "feat6_hist": HIST_IN_COLS,
}


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file cleanly."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def json_out(path: str | Path, obj: Any) -> Path:
    """Write JSON atomically via temp file + replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)
    return p


def csv_out(path: str | Path, df_or_rows: pd.DataFrame | Sequence[dict[str, Any]]) -> Path:
    """Write DataFrame or row dicts to CSV cleanly."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = df_or_rows if isinstance(df_or_rows, pd.DataFrame) else pd.DataFrame(df_or_rows)
    tmp = p.with_suffix(p.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(p)
    return p


def npz_out(path: str | Path, **arrays: Any) -> Path:
    """Write compressed NPZ atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)
    return p


def w_to_f(values: ArrayLike) -> NDArray[np.float64]:
    """Convert Wolfram/user order (W1 UR, W2 LR, W3 UL, W4 LL) to FEM order (F1 UL, F2 UR, F3 LL, F4 LR)."""
    v = np.asarray(values, dtype=float)
    return -v.reshape(*v.shape[:-1], 4, 2)[..., [2, 0, 3, 1], :].reshape(v.shape)


def f_to_w(values: ArrayLike) -> NDArray[np.float64]:
    """Invert FEM order back to Wolfram/user order."""
    v = np.asarray(values, dtype=float)
    return -v.reshape(*v.shape[:-1], 4, 2)[..., [1, 3, 0, 2], :].reshape(v.shape)


def sort_in_phase_minima(X_6: ArrayLike) -> NDArray[np.float64]:
    """Sort 3 in-phase (x, y) minima pairs by polar angle in [0, 2*pi) about the origin."""
    X = np.asarray(X_6, dtype=float)
    return sort_points_by_polar_angle(X.reshape(-1, 3, 2)).reshape(X.shape)


def build_stage3_estimator(
    family: str,
    random_state: int = 42,
    params: Mapping[str, Any] | None = None,
    rf_n_jobs: int = 4,
) -> object:
    """Build standardized MLP, Ridge, or Random Forest regressor matching Stage 1 / original protocol."""
    if family == "mlp":
        mlp = MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1.0e-4,
            batch_size=32,
            learning_rate_init=1.0e-3,
            max_iter=3000,
            tol=1.0e-4,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=100,
            random_state=random_state,
        )
        est = TransformedTargetRegressor(
            regressor=Pipeline((("x_scaler", StandardScaler()), ("regressor", mlp))),
            transformer=StandardScaler(),
        )
    elif family == "ridge":
        est = TransformedTargetRegressor(
            regressor=Pipeline((("x_scaler", StandardScaler()), ("regressor", Ridge(alpha=1.0)))),
            transformer=StandardScaler(),
        )
    elif family == "random_forest":
        est = RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=rf_n_jobs,
            max_features=1.0,
        )
    else:
        raise ValueError(f"Unknown model family: {family}")

    if params:
        est.set_params(**params)
    return est


def compute_regression_metrics(
    y_true_w_m: NDArray[np.float64],
    y_pred_w_m: NDArray[np.float64],
) -> dict[str, float]:
    """Compute all Section 17 scalar metrics in micrometres from (N, 8) ground truth & prediction."""
    y = np.asarray(y_true_w_m, dtype=float)
    p = np.asarray(y_pred_w_m, dtype=float)
    if y.ndim != 2 or y.shape[1] != 8 or p.shape != y.shape or len(y) == 0:
        raise ValueError("Expected nonempty matching (N, 8) arrays")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
        raise ValueError("Non-finite values in predictions or targets")

    r_um = MICROMETRES_PER_METRE * (p - y)
    abs_um = np.abs(r_um)
    pos_err_um = np.linalg.norm(r_um.reshape(-1, 4, 2), axis=2)

    denom = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    r2_vec = 1.0 - np.divide(
        np.sum((p - y) ** 2, axis=0),
        denom,
        out=np.full(8, np.nan),
        where=denom > 0,
    )

    return {
        "n_samples": float(len(y)),
        "coordinate_mae_um": float(np.mean(abs_um)),
        "coordinate_rmse_um": float(np.sqrt(np.mean(r_um * r_um))),
        "mean_position_error_um": float(np.mean(pos_err_um)),
        "median_position_error_um": float(np.median(pos_err_um)),
        "p90_position_error_um": float(np.quantile(pos_err_um, 0.90)),
        "p95_position_error_um": float(np.quantile(pos_err_um, 0.95)),
        "p99_position_error_um": float(np.quantile(pos_err_um, 0.99)),
        "max_position_error_um": float(np.max(pos_err_um)),
        "max_coordinate_error_um": float(np.max(abs_um)),
        "mean_component_r2": float(np.mean(r2_vec)),
        "mean_signed_residual_um": float(np.mean(r_um)),
        "residual_sd_um": float(np.std(r_um, ddof=1)),
    }


def compute_component_metrics(
    y_true_w_m: NDArray[np.float64],
    y_pred_w_m: NDArray[np.float64],
    model_label: str,
) -> list[dict[str, Any]]:
    """Compute component-wise MAE, RMSE, R2, signed bias, SD, median, P95, Max in W & F orders."""
    rows: list[dict[str, Any]] = []
    for convention, cols, yt, yp in (
        ("F", F_TARGET_COLS, w_to_f(y_true_w_m), w_to_f(y_pred_w_m)),
        ("W", W_TARGET_COLS, np.asarray(y_true_w_m, dtype=float), np.asarray(y_pred_w_m, dtype=float)),
    ):
        r_um = MICROMETRES_PER_METRE * (yp - yt)
        for i, col in enumerate(cols):
            ri = r_um[:, i]
            ai = np.abs(ri)
            denom = float(np.sum((yt[:, i] - yt[:, i].mean()) ** 2))
            r2 = float(1.0 - np.sum((yp[:, i] - yt[:, i]) ** 2) / denom) if denom > 0 else float("nan")
            rows.append(
                {
                    "model": model_label,
                    "convention": convention,
                    "component": col,
                    "mae_um": float(np.mean(ai)),
                    "rmse_um": float(np.sqrt(np.mean(ri * ri))),
                    "r2": r2,
                    "mean_signed_residual_um": float(np.mean(ri)),
                    "residual_sd_um": float(np.std(ri, ddof=1)),
                    "median_ae_um": float(np.median(ai)),
                    "p95_ae_um": float(np.quantile(ai, 0.95)),
                    "max_ae_um": float(np.max(ai)),
                }
            )
    return rows


def config_losses(
    y_true_w_m: NDArray[np.float64],
    y_pred_w_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return per-configuration (N, 3) array of (config_mae_um, config_mse_um2, config_mean_pos_err_um)."""
    r_um = MICROMETRES_PER_METRE * (np.asarray(y_pred_w_m, dtype=float) - np.asarray(y_true_w_m, dtype=float))
    pos = np.linalg.norm(r_um.reshape(-1, 4, 2), axis=2)
    return np.column_stack([
        np.mean(np.abs(r_um), axis=1),
        np.mean(r_um * r_um, axis=1),
        np.mean(pos, axis=1),
    ])


def paired_bootstrap(
    losses: NDArray[np.float64],
    n_resamples: int = 10000,
    seed: int = 159168,
    batch: int = 64,
) -> NDArray[np.float64]:
    """Paired cluster bootstrap over complete configurations.

    losses shape: (N, M, 3) with [MAE, MSE, mean_2D_pos_err].
    Returns draws of shape (n_resamples, M, 3) with [MAE, RMSE, mean_2D_pos_err],
    computing RMSE = sqrt(mean(config_MSE)) rigorously.
    """
    x = np.asarray(losses, dtype=float)
    if x.ndim != 3 or x.shape[2] != 3 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Invalid losses array for paired_bootstrap")
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    m = x.shape[1]
    out = np.empty((n_resamples, m, 3), dtype=float)
    for start in range(0, n_resamples, batch):
        stop = min(start + batch, n_resamples)
        idx = rng.integers(0, n, size=(stop - start, n))
        out[start:stop] = x[idx].mean(axis=1)
    out[:, :, 1] = np.sqrt(out[:, :, 1])
    return out
