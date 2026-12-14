# Stage 3 Machine-Learning Report (`PHYSSCR-159168`)

## 1. Controlled Experimental Design & Feature Sets

All primary and secondary models were trained on the exact same **`4,000`** training configurations and evaluated on the exact same **`1,000`** held-out configurations (`0` excluded, `0` overlap) predicting identical 8D electrode displacements (`w1_dx_m..w4_dy_m`, reported in both W and F conventions in `µm`):

| Model Label | Input Features | Count | Training Regime |
|---|---|---:|---|
| `MLP-6` (Baseline) | Recalculated `0.100 mm` in-phase `(x, y)` × 3 | 6 | `128-64` ReLU Adam, 5 seeds |
| `MLP-8` (Primary Extended) | `MLP-6` + opposite-phase `(x_opp, y_opp)` | 8 | `128-64` ReLU Adam, 5 seeds |
| `MLP-10` (+Opp Curvature) | `MLP-8` + opposite-phase Hessian eigenvalues `(λ1, λ2)` | 10 | `128-64` ReLU Adam, 5 seeds |
| `MLP-16` (+All Curvatures) | `MLP-10` + polar-aligned in-phase eigenvalues (× 6) | 16 | `128-64` ReLU Adam, 5 seeds |
| `MLP-16-log` (Ablation) | Same 16 features with `log10(λ)` for eigenvalues | 16 | `128-64` ReLU Adam, 5 seeds |
| `MLP-6-hist-500` (Ref) | Historical `0.500 mm` in-phase `(x, y)` × 3 | 6 | `128-64` ReLU Adam, 5 seeds |
| `MLP-6-orig-full` (Ref) | Saved original `mlp.joblib` (`N_train = 41,579`, `0.500 mm`) | 6 | Read-only eval on test `1,000` |
| `Ridge-{6,8,10,16}`, `RF-{6,8,10,16}` | Linear Ridge (`α=1.0`) & Random Forest (`300` trees, 5 seeds) | 6–16 | Matched train/test `4,000/1,000` |

## 2. Held-Out Performance Results (`N_train = 4,000`, `N_test = 1,000`)

From `tables/model_performance_summary.csv`:

| Model | Seeds | MAE (mean ± SD, µm) | RMSE (mean ± SD, µm) | Mean 2D Pos Err (µm) | P95 Pos Err (µm) | Mean `R²` |
|---|---:|---:|---:|---:|---:|---:|
| **`MLP-6`** | 5 | `109.74 ± 1.03` | `139.64 ± 0.99` | `173.95` | `347.34` | `0.7681` |
| **`MLP-8`** | 5 | `108.26 ± 0.56` | `138.11 ± 1.18` | `171.71` | `345.13` | `0.7732` |
| **`MLP-10`** | 5 | **`69.78 ± 0.97`** | **`88.38 ± 1.07`** | **`101.27`** | **`242.98`** | **`0.9071`** |
| **`MLP-16`** | 5 | `70.94 ± 0.77` | `90.16 ± 0.96` | `103.15` | `250.73` | `0.9033` |
| `MLP-16-log` | 5 | `71.01 ± 0.66` | `90.33 ± 0.89` | `103.60` | `247.99` | `0.9030` |
| `MLP-6-hist-500` | 5 | `109.55 ± 0.78` | `139.33 ± 0.79` | `173.68` | `345.63` | `0.7692` |
| `MLP-6-orig-full-h0100` | 1 | `102.40` | `132.17` | `163.65` | `332.20` | `0.7923` |
| `MLP-6-orig-full-h0500` | 1 | `102.63` | `132.38` | `163.98` | `332.04` | `0.7917` |
| `Ridge-6 / Ridge-8 / Ridge-10` | 1 | `170.79 / 139.63 / 112.45` | `209.49 / 172.72 / 139.17` | `264.27 / 218.39 / 175.53` | `500.02 / 409.01 / 334.52` | `0.478 / 0.645 / 0.770` |
| `RF-6 / RF-8 / RF-10 / RF-16` | 5 | `149.74 / 134.12 / 114.16 / 115.07` | `183.83 / 164.52 / 138.12 / 139.48` | `233.66 / 209.24 / 175.69 / 177.42` | `438.43 / 393.19 / 330.90 / 334.20` | `0.598 / 0.678 / 0.773 / 0.769` |

## 3. Training-Only Hyperparameter Sensitivity Check

Evaluated via Stage 1's `6` candidate architectures on an inner `3,200 / 800` training split (`random_state=159169`, `0` test leakage, `hp_search_inner_val.csv`), then refitted on all `4,000` train rows (seed `42`):

- `MLP-opt-6` (cand `5`): MAE `108.20 µm`, RMSE `138.45 µm`, `R² = 0.7721`
- `MLP-opt-8` (cand `4`): MAE `107.60 µm`, RMSE `137.72 µm`, `R² = 0.7745`
- **`MLP-opt-10`** (cand `4`): MAE **`69.69 µm`**, RMSE **`88.72 µm`**, `R² = 0.9064`
- `MLP-opt-16` (cand `3`): MAE `70.13 µm`, RMSE `89.30 µm`, `R² = 0.9052`

Mildly optimizing the MLP architecture preserves the exact hierarchy: `(x_opp, y_opp)` alone yields `< 1 µm` gain, whereas adding `opp_min_eig{1,2}` cuts MAE by `~35–36%`.

## 4. Learning Curves (`N_train = 250..4,000`, 3 Nested Realizations Each)

From `tables/learning_curves_summary.csv` (`figures/fig07_learning_curves.pdf`):

| `N_train` | `MLP-6` MAE (µm) | `MLP-8` MAE (µm) | `MLP-10` MAE (µm) | `MLP-16` MAE (µm) |
|---:|---:|---:|---:|---:|
| `250` | `130.17 ± 1.96` | `129.41 ± 0.57` | **`95.47 ± 0.51`** | `99.19 ± 1.54` |
| `500` | `124.41 ± 2.20` | `122.60 ± 0.79` | **`88.77 ± 3.24`** | `91.16 ± 1.95` |
| `1,000` | `120.08 ± 1.57` | `117.21 ± 0.45` | **`80.76 ± 0.54`** | `84.67 ± 1.97` |
| `2,000` | `115.95 ± 1.31` | `114.61 ± 0.91` | **`75.92 ± 1.18`** | `78.08 ± 0.96` |
| `4,000` | `109.96 ± 0.38` | `108.33 ± 0.58` | **`69.16 ± 1.17`** | `72.29 ± 2.58` |

At only `N_train = 250` training geometries, **`MLP-10` (`95.47 µm`) already outperforms the full `41,579`-configuration 6-input baseline (`102.40 µm`)**. Because the primary `36.4%` conclusion is clear, consistent across all 5 seeds, 3 architectures, and all learning-curve sizes, Section 20 criteria cleanly justify stopping at `5,000` configurations rather than running `10,000`, while noting `MLP-10` still gains `~6.8 µm` from `2,000 -> 4,000` (leaving further sample-size scaling open).

## 5. Key Model Limitations

1. Error reduction requires curvature observables (`MLP-10`), not opposite-phase minimum position alone (`MLP-8`).
2. Even `MLP-10` leaves `69.78 µm` coordinate MAE (`~242 µm` RMSE in collective electrode rotation `mode5_rigid_rotation`), proving 8 or 10 observables do **not** eliminate all symmetry/rotational ambiguity.
3. No claim of experimental calibration is made; physical noise in `opp_min_eig` corresponds to secular-frequency / trap-stiffness precision rather than camera pixel localization alone.
