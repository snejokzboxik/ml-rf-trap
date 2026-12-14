# Stage 3 Integrated Scientific Report — Extended Physical Observables and Inverse ML Reconstruction (`PHYSSCR-159168`)

**Manuscript**: *Machine-Learning-Based Estimation of Electrode Displacements in a Quadrupole Ion Trap* (Physica Scripta, ID: `PHYSSCR-159168`)  
**Branch**: `revision/stage-03-extended-observables` (from Stage 2 `82f40fac4970bdf0b52d0246bc137ae1ea33fc6a`)

---

## 1. Executive Summary & Answer to Central Research Question

Stage 3 uses a fixed dataset of **`5,000` electrode geometries** (`4,000` train / `1,000` test, `h = 0.100 mm`, `0` failures):

1. **Opposite-phase minimum position alone (`MLP-8`, `8` inputs → `8` outputs) provides only a negligible improvement (`~1.48 µm` / `1.35%`) over `MLP-6`**: `108.26 ± 0.56 µm` vs `109.74 ± 1.03 µm` (single seed-42 95% bootstrap CI `[-0.44, +3.34] µm`; `5`-seed ensemble `[+0.33, +2.63] µm`). Why? Linear models (`Ridge-8`: `+31.16 µm`) and trees (`RF-8`: `+15.62 µm`) benefit substantially, **but a nonlinear MLP already recovers `(x_opp, y_opp)` from the 6 in-phase minima with `R² = 0.9962` (`MAE = 8.25 µm`)**, leaving almost no independent physical information for the neural network.
2. **Opposite-phase quadrupole curvature (`MLP-10`, adding `opp_min_eig1, opp_min_eig2`) yields a transformative `~36.4%` MAE reduction (`~39.6%` in 5-seed ensembles)**: MAE drops to **`69.78 ± 0.97 µm`**, RMSE to **`88.38 ± 1.07 µm`**, mean 2D electrode error to **`101.27 µm`**, and mean component `R²` jumps from `0.7681` to **`0.9071`** (seed-42 paired 95% CI vs `MLP-6`: **`[+34.77, +42.64] µm`**; vs `MLP-8`: **`[+33.40, +41.15] µm`**; `5/5` seeds improve). Unlike `(x_opp, y_opp)`, opposite-phase curvature is **`94.5%` predictable-independent** of the 6 in-phase minima (`R² = 0.0545`) and **reduces the uniform radial-breathing error mode by `20×` (`279.0 -> 14.1 µm` RMSE, `R²: 0.069 -> 0.9976`)**.
3. **In-phase curvatures (`MLP-16`) add noise (`70.94 ± 0.77 µm`)** because flat quasi-octupole wells (`~1,950 V^2/m^4`) exhibit `2.24%–85.8%` mesh sensitivity vs `0.0068%` for opposite-phase quadrupole wells (`~4.43 × 10^8 V^2/m^4`).
4. **Even `10` or `16` observables do NOT eliminate all non-uniqueness**: collective azimuthal electrode rotation (`mode5_rigid_rotation`, `RMSE = 242.2 µm`, `R² = 0.294`) accounts for `~94%` of all remaining error in `MLP-10`.

---

## 2. Extended Dataset & Numerical Provenance

- **Cohort (`configs/selected_5000.csv`, `seed = 20260301`)**: `4,000` training and `1,000` held-out test geometries sampled without replacement from the original `41,579 / 10,395` (`random_state=42`) split of `synthetic_clean_ml.csv` (`N = 51,974`), preserving exact `sample_id`, `original_row_index`, `source_seed`, and historical `0.500 mm` coordinates (`hist_min1..3`).
- **FEM generation (`datasets/extended_observables_5000.parquet`)**: Computed at `h = 0.100 mm` (`35,222` nodes average) with LU factorization reuse (`mean_t_opp_solve_s = 0.0212 s`, `9,285.9 s` total wall time on `6` workers). **All `5,000 / 5,000` (`100.0%`)** configurations succeeded and passed both in-phase (`3` minima, separation `>= 0.15 mm`) and opposite-phase (`1` minimum, positive definite Hessian) validity criteria, with polar-angle-aligned Hessian extraction verified to `0.0` relative error (`logs/pilot_validation.json`).

---

## 3. Primary ML & Statistical Comparisons (`N_train = 4,000`, `N_test = 1,000`)

Detailed metrics (`tables/model_performance_summary.csv`, `tables/paired_bootstrap_comparisons.csv`, `figures/fig01`–`fig05`):

| Model Label | Inputs | Seeds | MAE ± SD (µm) | RMSE ± SD (µm) | 2D Pos Err (µm) | Mean `R²` | Paired MAE Diff vs `MLP-6` (`seed42` 95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| `MLP-6` | 6 | 5 | `109.74 ± 1.03` | `139.64 ± 0.99` | `173.95` | `0.7681` | Reference (`h = 0.100 mm`) |
| `MLP-8` | 8 | 5 | `108.26 ± 0.56` | `138.11 ± 1.18` | `171.71` | `0.7732` | `+1.46 [-0.44, +3.34] µm` (`ens5`: `+1.48 [+0.33, +2.63]`) |
| **`MLP-10`** | 10 | 5 | **`69.78 ± 0.97`** | **`88.38 ± 1.07`** | **`101.27`** | **`0.9071`** | **`+38.71 [+34.77, +42.64] µm`** (`ens5`: **`+41.97 [+38.35, +45.58]`**) |
| `MLP-16` | 16 | 5 | `70.94 ± 0.77` | `90.16 ± 0.96` | `103.15` | `0.9033` | `+39.40 [+35.67, +43.10] µm` (`ens5`: `-1.34` vs `MLP-10`) |
| `MLP-16-log` | 16 | 5 | `71.01 ± 0.66` | `90.33 ± 0.89` | `103.60` | `0.9030` | `+38.60 µm` (`5`-seed avg) |
| `MLP-6-hist-500` | 6 | 5 | `109.55 ± 0.78` | `139.33 ± 0.79` | `173.68` | `0.7692` | `-0.04 [-1.45, +1.33] µm` (mesh invariant) |
| `MLP-6-orig-full` | 6 | 1 | `102.40` | `132.17` | `163.65` | `0.7923` | `+7.14 [+5.37, +8.87] µm` (`N_train = 41,579` sample-size gain) |
| `Ridge-6 / Ridge-8 / Ridge-10` | 6–10 | 1 | `170.79 / 139.63 / 112.45` | `209.49 / 172.72 / 139.17` | `264.27 / 218.39 / 175.53` | `0.478 / 0.645 / 0.770` | Linear gain from `x_opp, y_opp` & curvature |
| `RF-6 / RF-8 / RF-10` | 6–10 | 5 | `149.74 / 134.12 / 114.16` | `183.83 / 164.52 / 138.12` | `233.66 / 209.24 / 175.69` | `0.598 / 0.678 / 0.773` | Same monotone hierarchy |

## 4. Learning Curves, Noise Robustness & Section 20 Decision

- **Sample efficiency (`fig07`, `tables/learning_curves_summary.csv`)**: From `N_train = 250 -> 500 -> 1,000 -> 2,000 -> 4,000`:
  - `MLP-6`: `130.17 -> 124.41 -> 120.08 -> 115.95 -> 109.96 µm`
  - `MLP-8`: `129.41 -> 122.60 -> 117.21 -> 114.61 -> 108.33 µm`
  - **`MLP-10`**: **`95.47 -> 88.77 -> 80.76 -> 75.92 -> 69.16 µm`**
  Because every seed, architecture, and sample size cleanly resolves the scientific question with >35% margin, Section 20 criteria cleanly stop FEM generation at `5,000` geometries.
- **Coordinate Noise & Bias (`20` realizations × `5` seeds, `tables/noise_robustness_summary.csv`, `fig08`)**:
  - Clean `MLP-8` edge (`+1.48 µm`) holds at `σ = 5 µm` (`+1.41 µm`), `σ = 10 µm` (`+1.28 µm`), narrows at `σ = 25 µm` (`+0.30 µm`), and **reverses at `σ = 50 µm`** (`116.18 µm` vs `113.31 µm`, `-2.86 µm`) due to independent noise on `(x_opp, y_opp)`.
  - Under synthetic relative curvature uncertainty (`tables/mlp10_combined_noise_summary.csv`, `synthetic_curvature_noise_summary.csv`), `MLP-10` stays **`72.84 µm`** at `δ_rel = 1%` (and **`84.58 µm`** even at `σ = 50 µm` + `δ_rel = 1%`), rising to `107.78 µm` at `δ_rel = 5%` and `170.47 µm` at `δ_rel = 10%`.

## 5. Physical Interpretation & Conclusions

From orthogonal 8D electrode-symmetry decomposition (`tables/physical_mode_decomposition.csv`, `fig11`):

| Physical Symmetry Mode (F-order) | `MLP-6` RMSE (µm) / `R²` | `MLP-8` RMSE (µm) / `R²` | `MLP-10` RMSE (µm) / `R²` | Physical Meaning |
|---|---:|---:|---:|---|
| `mode1..2_rigid_shift_{x,y}` | `28.98, 25.17` (`0.990–0.993`) | `19.19, 20.15` (`0.995`) | `19.07, 19.61` (`0.996`) | Trap center shift |
| **`mode3_radial_breathing`** | **`279.04` (`0.0689`)** | **`275.83` (`0.0901`)** | **`14.14` (`0.9976`)** | Symmetric bore expansion/contraction |
| `mode4,6,7,8` (stretch/shear/diag) | `17.50–30.84` (`0.987–0.996`) | `21.15–35.34` (`0.984–0.995`) | `22.13–36.93` (`0.982–0.994`) | Quadrupole/octupole shape modes |
| **`mode5_rigid_rotation`** | **`273.02` (`0.1033`)** | **`270.13` (`0.1222`)** | **`242.17` (`0.2944`)** | Collective azimuthal rotation |

**Conclusions**: Opposite-phase quadrupole minimum coordinates alone (`MLP-8`) barely improve nonlinear MLP reconstruction because they are already `99.6%` implicit in the three in-phase minima. Adding opposite-phase quadrupole confinement curvature (`MLP-10`, physically corresponding to secular trap frequencies) resolves the radial breathing nullspace (`279 -> 14 µm`) and cuts overall reconstruction MAE by `~36.4%` (`109.7 -> 69.8 µm`), while global rotational symmetry remains a fundamental residual ambiguity (`~242 µm` RMSE in `mode5`).
