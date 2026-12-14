# Stage 3 FEM Numerical Methodology and Observable Audit (`PHYSSCR-159168`)

## 1. Physical Model & Provenance Reconciliation

All `5,000` electrode geometries were drawn deterministically (`seed = 20260301`) from `validation_results/generated_dataset_merged_51974/synthetic_clean_ml.csv` (`N = 51,974`, SHA-256 `cb728c6d0453f184b360532d5eaeba620a6cefb9048ca6bd852182978ba435ce`), preserving the exact `random_state=42` split (`4,000` train / `1,000` test, `0` overlap):

- **Trap geometry**: Four parallel circular electrodes (`R_elec = 10.0 mm`) around nominal trap bore `r_0 = 11.48 mm` inside grounded boundary `R_out = 50.0 mm`.
- **Electrode convention**: Verified `0.0` discrepancy between `w_to_f(w)` (`F1=-W3, F2=-W1, F3=-W4, F4=-W2`) and stored `f1..f4` columns across all `5,000` rows.
- **Mesh resolution & provenance**: Historical dataset minima (`hist_min{1..3}_{x,y}_m`) were generated under Stage 2's audited `h = 0.500 mm` settings (~`3,990` nodes). All Stage 3 observables (both in-phase and opposite-phase) are computed cleanly at the current validated **`h_central = 0.100 mm`**, `h_electrode = 0.100 mm`, `h_outer = 2.0 mm` (`MeshSizeMin = 0.100 mm`, `MeshSizeMax = 1.0 mm`, `mean_node_count = 35,222.1`, `mean_triangle_count = 68,439.2`). Historical coordinates are preserved separately for the `MLP-6-hist-500` control model and never mixed with `0.100 mm` features.

## 2. Numerical Implementation & Polar-Aligned Hessian Extraction

`revision/stage_03/scripts/fem_observables.py` solves both boundary-value problems on the **same P1 finite-element mesh** with **single stiffness assembly (`K`) and single SuperLU factorization (`splu`)**:

1. **In-phase driving (`+1, +1, +1, +1 V`)**: Detects `3` robust-accepted minima inside `|x|, |y| <= 8.0 mm` with pairwise separation `>= 0.15 mm`. Explicitly sorts `res_in.minima` by polar angle `atan2(y, x) mod 2pi` *before* extracting Hessians so `(in_min{k}_x_m, in_min{k}_y_m)`, `in_min{k}_psi`, `in_min{k}_hess_{xx,xy,yy}`, and ascending eigenvalues `(in_min{k}_eig1, in_min{k}_eig2)` correspond to the identical minimum (fixing a Stage 2 helper omission).
2. **Opposite-phase quadrupole driving (`+1, -1, -1, +1 V`)**: Reuses the LU factorization (`mean_t_opp_solve_s = 0.02119 s`) to detect the single central RF quadrupole minimum `(opp_min_x_m, opp_min_y_m)` and its local 9-point finite-difference pseudopotential Hessian (`hessian_step_m = 1e-6 m`).
3. **Excluded uninformative quantity**: At the ideal RF field nulls `E = 0`, `Psi = |E|^2` vanishes to numerical roundoff (`opp_min_psi` median `1.97 × 10^-31 V^2/m^2`; `in_min1_psi` median `1.93 × 10^-34 V^2/m^2`). These are saved only for diagnostic verification and strictly excluded from all ML models.

## 3. Pilot Validation & Curvature Reliability Audit

From `revision/stage_03/logs/pilot_validation.json`:

| Check | Result |
|---|---|
| `12` overlapping Stage 2 configs (in-phase & opp-phase coords) | **`0.0 µm`** max discrepancy |
| Opposite-phase eigenvalues vs Stage 2 (`hessian_step = 1 µm` vs multi-step) | `4.93 × 10^-5` max relative diff |
| Polar-aligned in-phase Hessian verification | **`0.0`** relative error |
| W-to-F transform check & Serial (`1`) vs Parallel (`6`) match | **`0.0`** max difference |
| Curvature stability (`20` configs, `h = 0.100 -> 0.050 mm`): `opp_min_eig` | Median rel diff **`6.77 × 10^-5`** (`0.0068%`), P95 `2.04 × 10^-4`, max `2.32 × 10^-4`, `0` non-positive |
| Curvature stability (`20` configs, `h = 0.100 -> 0.050 mm`): `in_min_eig` | Median rel diff **`0.0224`** (`2.24%`), P95 `10.1%`, max `85.8%`, `0` non-positive |

**Physical scale explanation**: Opposite-phase quadrupole confinement at `(x_opp, y_opp)` is steep (`opp_min_eig1` range `[3.79, 5.35] × 10^8 V^2/m^4`, median `4.427 × 10^8`, median anisotropy `0.0133%`), yielding sub-`0.01%` discretization error at `h = 0.100 mm`. By contrast, in-phase quasi-octupole wells are `~2.3 × 10^5×` flatter (`in_min1_eig1` median `1,950 V^2/m^4`, min `8.54`), explaining their `2.24%–85.8%` mesh sensitivity.

## 4. Campaign Completion & Acceptance Statistics (`N = 5,000`)

From `revision/stage_03/datasets/dataset_manifest.json` and `results/fem_observables/fem_summary.json`:

- **Attempted / Completed**: **`5,000 / 5,000` (`100.0%`)**, **`0` solver/mesh/geometry failures**.
- **In-phase acceptance (`3` minima, `min_sep >= 0.15 mm`)**: **`5,000 / 5,000` (`100.0%`)**.
- **Opposite-phase acceptance (`1` minimum, positive definite Hessian)**: **`5,000 / 5,000` (`100.0%`)**.
- **Complete feature intersection (`valid_all_features`)**: **`5,000 / 5,000`** (`4,000` train, `1,000` test, `0` excluded).
- **Dataset SHA-256**: Parquet `6b4b0ad0991fbf71e47d2c308b809db457fab8e6dfa1f24a93fb58ee3480fbeb` (`2.98 MB`), CSV `1911d5065fcef06b7b7c54511b48182090f6f2001e38f5d486b7e9198f81ad32` (`7.25 MB`).
