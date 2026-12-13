# Stage 2 Scientific Report — FEM Numerical Validation, Mesh Convergence, Forward Consistency, and Additional Physical Observables (`PHYSSCR-159168`)

**Manuscript**: *Machine-Learning-Based Estimation of Electrode Displacements in a Quadrupole Ion Trap* (Physica Scripta, ID: `PHYSSCR-159168`)  
**Branch**: `revision/stage-02-fem-validation` (Initial SHA: `5b48e4652b5ca51528f2d00e551017eeb8d04c44`)  

---

## 1. Research Objectives & Scope

The finite-element validation covers the following topics.

1. **Physical model & provenance verification** across the repository, Git history, and all four source-seed blocks (`N = 51,974`).
2. **Mesh-convergence study** (`200` stratified held-out configurations across `h = 0.100, 0.050, 0.025 mm`, plus `10` configurations down to `h = 0.0125 mm`, plus root-cause decomposition of residual discrepancies).
3. **Gradient-interpolation & higher-order FEM comparison** (`P1` vertex-averaged vs `P2` quadratic FEM `ElementTriP2` vs local degree-3 polynomial potential fit on `25` configurations).
4. **Sensitivity of the existing unmodified `mlp.joblib`** to refined FEM minimum coordinates (`0.500 -> 0.100 -> 0.050 -> 0.025 -> 0.0125 mm`).
5. **Expanded forward-consistency validation** (exact reproduction of the original `100`-row check + expansion to `1,000` held-out test configurations at both `h = 0.100 mm` and `h = 0.500 mm`).
6. **Measurement-noise forward-consistency validation** (`100` configurations across Gaussian `σ = 0, 5, 10, 25, 50 µm` and common-mode biases `+10, +25 µm`).
7. **Independent acceptance-rate & applicability-domain estimation** (`1,000` fixed uniform `[-500, 500] µm` proposals at both `h = 0.100 mm` and `h = 0.500 mm`).
8. **Additional physical observables** (`200` configurations under opposite-phase quadrupole driving with factorization reuse, curvature/Hessian extraction, and an extensible split-preserving bulk generator).

---

## 2. Physical Model & Repository Provenance Verification

### 2.1 Verified Physical Model (`src/rf_trap_forward/real_scale.py`, `synthetic_dataset.py`)
- **Geometry**: Four parallel circular electrodes (`R_elec = 10.0 mm`) inside a grounded circular outer boundary (`R_out = 50.0 mm`); nominal inner trap radius `r_0 = 11.48 mm` (center radius `21.48 mm`, nominal diagonal centers `(±15.18865, ±15.18865) mm`).
- **Electrode numbering**: Wolfram/user order `(W1 UR, W2 LR, W3 UL, W4 LL)` maps to FEM order `(F1 UL, F2 UR, F3 LL, F4 LR)` via `(F1, F2, F3, F4) = -(W3, W1, W4, W2)`.
- **Governing PDE**: 2D Laplace equation `∇²φ = 0` with Dirichlet conditions (`+1 V` on all four electrodes for in-phase driving; `(+1, -1, -1, +1) V` for opposite-phase quadrupole driving; `0 V` on the `50 mm` outer boundary). Effective-potential proxy `Ψ(r) = |E(r)|² = |-∇φ(r)|²` (normalized, omitting `q²/(4mω²)` prefactor).
- **Sampling & Acceptance Domain**: Eight transverse displacements sampled independently and uniformly on `[-500, 500] µm`; minima detected inside `|x|, |y| <= 8.0 mm` using `minima_mode="robust"`; accepted configurations require exactly `3` robust-accepted minima with pairwise separation `>= 0.15 mm`.

### 2.2 Critical Discrepancy & Provenance Finding (`MESH_PROVENANCE_AUDIT.md`)
- Audit of Git history and a 30-configuration stratified audit (`exp_prov_30`, seed `20260206`) across all four source-seed blocks (`20260721_part1`, `20260721_part2`, `20260723`, `20260725`, `31415`) proved that **all 51,974 rows of `synthetic_clean_ml.csv` and `mlp.joblib` were generated under commit `2ad37a6` (`h_central = 0.500 mm`, `h_electrode = 0.500 mm`, `h_outer = 2.0 mm`, `MeshSizeMin = 0.250 mm`, `MeshSizeMax = 2.0 mm`, ~3,990 nodes / ~7,370 triangles)**:
  - `hist_2ad37a6` (`0.500 mm`) reproduces all 30 configurations across all 4 seeds to `<= 5.53 × 10^-8 µm` (`0.000000055 µm`).
  - `curr_104eb11` (`0.100 mm`, ~35,220 nodes) differs from the stored `0.500 mm` minima by `24.94–34.26 µm` mean (`73.26 µm` max).
- Commits `76c82f9` and `104eb11` updated `src/rf_trap_forward/` to `h_central = 0.100 mm` (`MeshSizeMin = 0.100 mm`, `MeshSizeMax = 1.0 mm`), and `generate_perforated_disk_mesh()` hardcoded `GMSH_MESH_SIZE_MIN_M = 1.0e-4` (`0.10 mm`). For Stage 2 mesh refinement (`h < 0.100 mm`), `fem_core.generate_stage2_mesh` lowers `Mesh.MeshSizeMin` to `min(1e-4, h_central, h_electrode)` while preserving all other `104eb11` parameters.

---

## 3. Experiment A — Stratified Held-Out Selection

From the `10,395`-row held-out evaluation split (`split_inverse_dataset(..., test_size=0.2, random_state=42)` of `synthetic_clean_ml.csv`), minimum pairwise separation ranges from `0.6438 mm` to `8.9113 mm` (zero test rows exist below `0.60 mm`). Using fixed seed `20260201` (`configs/exp_a_selected_200.csv`), `200` configurations (`40` per stratum) were drawn evenly across displacement-norm quantiles:

| Stratum | Separation Range (mm) | Held-Out Pool Count | Population Fraction | Selected `n` |
|---|---|---:|---:|---:|
| `S1_<1.50mm` | `[0.644, 1.500)` | 40 | 0.385% | 40 (all) |
| `S2_1.50-2.50mm` | `[1.500, 2.500)` | 285 | 2.742% | 40 |
| `S3_2.50-4.00mm` | `[2.500, 4.000)` | 1,631 | 15.690% | 40 |
| `S4_4.00-5.50mm` | `[4.000, 5.500)` | 3,563 | 34.276% | 40 |
| `S5_>=5.50mm` | `[5.500, 8.911]` | 4,876 | 46.907% | 40 |

Both unweighted (oversampling near-threshold cases) and stratum-population-reweighted statistics are reported.

---

## 4. Experiments B & C — Mesh Convergence (`0.100 -> 0.050 -> 0.025 -> 0.0125 mm`)

### 4.1 Experiment B (`200` configs × `3` meshes = `600` solves, `0` failures)
All `200/200` configurations produced `3` accepted minima (`>= 0.15 mm` separation) at every resolution (`0` status flips). Typical node/triangle counts: `35,228 / 68,450` (`h = 0.100 mm`), `105,143 / 208,281` (`h = 0.050 mm`), and `383,894 / 765,782` (`h = 0.025 mm`). Using optimal permutation matching (`tables/mesh_convergence_summary.csv`, `figures/fig01`–`fig04`):

| Mesh Pair | Weighting | Mean (µm) | Median (µm) | RMS (µm) | SD (µm) | P90 (µm) | P95 (µm) | Max (µm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0.100 -> 0.050 mm` | Unweighted (stratified) | 3.131 | 2.327 | 4.029 | 2.541 | 5.723 | 7.740 | 16.659 |
| `0.100 -> 0.050 mm` | Population-reweighted | 1.993 | 1.683 | 2.294 | 1.137 | 3.497 | 3.946 | 16.659 |
| `0.050 -> 0.025 mm` | Unweighted (stratified) | 3.027 | 2.103 | 4.004 | 2.628 | 6.058 | 7.952 | 17.765 |
| `0.050 -> 0.025 mm` | Population-reweighted | 1.826 | 1.586 | 2.073 | 0.982 | 2.819 | 3.385 | 17.765 |
| `0.100 -> 0.025 mm` | Unweighted (stratified) | 3.455 | 2.410 | 4.545 | 2.961 | 6.787 | 8.324 | 23.641 |
| `0.100 -> 0.025 mm` | Population-reweighted | 2.175 | 1.828 | 2.540 | 1.313 | 3.446 | 4.657 | 23.641 |
| `orig_0.500 -> 0.100 mm` | Unweighted (stratified) | 38.134 | 31.263 | 43.997 | 21.999 | 70.884 | 79.694 | 149.534 |
| `orig_0.500 -> 0.100 mm` | Population-reweighted | 26.482 | 25.432 | 28.245 | 9.825 | 38.112 | 44.202 | 149.534 |

**Dependence on physical geometry**: Discrepancy correlates strongly and inversely with minimum pairwise separation (`Spearman rho = -0.6834, p = 7.18e-29` for `0.050->0.025 mm`), dropping monotonically from `S1 (<1.50 mm)` (`6.07 µm` mean) to `S5 (>=5.50 mm)` (`1.58 µm` mean), and inversely with outer radial position (`rho = -0.3858, p = 1.69e-8`), with no significant correlation with electrode displacement norm (`rho = -0.123, p = 0.083`).

### 4.2 Experiment C (`10` configs at `h = 0.0125 mm`, `~1.497M` nodes / `~2.992M` tris, `amg_cg`)
All `10/10` (`4` typical median, `3` near-threshold, `3` largest `0.050->0.025` jumps) converged with `rel_res <= 9.23e-13` and `3` accepted minima (`results/fine_mesh_validation/fine_mesh_10.csv`):
- `0.100 -> 0.050 mm`: mean `5.651 µm`, median `3.409 µm`, max `16.659 µm`.
- `0.050 -> 0.025 mm`: mean `8.372 µm`, median `8.577 µm`, max `17.765 µm`.
- `0.025 -> 0.0125 mm`: mean **`4.039 µm`**, median **`3.553 µm`**, max **`8.039 µm`** (`1.039–2.114 µm` on the `4` typical configs).

### 4.3 Root-Cause Decomposition of the ~2–4 µm / ~8–17 µm Residual Plateau
On the `10` Experiment C configurations (`tables/residual_discrepancy_decomposition.csv`, `figures/fig13`):
1. **Minimum-localization (`L-BFGS-B`)**: `3.6 × 10^-15 µm` vs tightened optimizer (`1e-8 m`), `0.0000 µm` vs exact analytical triangle cell-zero root (`0%` contribution).
2. **Decoupled fixed boundaries**: Holding `h_electrode = 0.100 mm` and `MeshSizeMax = 1.0 mm` fixed creates a ~6 µm floor on near-threshold cases; **coupled global refinement** (`electrode = central = h`, `outer = 10h`) reduces `0.050 -> 0.025 mm` discrepancy **3.5×** from `8.372 µm` (`max 17.77`) to **`2.381 µm` mean** (`max 4.06 µm`; `1.361 µm` typical).
3. **P1 element discretization & triangle-orientation sensitivity in flat wells**: Switching Gmsh from Frontal-Delaunay (`Alg 6`) to Delaunay (`Alg 5`) at fixed `h = 0.050 mm` shifts P1 minima by `25.75 µm` (`4.81 µm` typical median), while upgrading to **P2 quadratic FEM** cuts the typical `0.100->0.050 mm` median shift 4× to **`0.479 µm`**.

---

## 5. Experiment D — Gradient Interpolation & P2 Quadratic FEM Comparison

Evaluated on `25` stratified configurations (`5` per stratum) at `h = 0.100 mm` and `h = 0.050 mm` (`tables/interpolation_comparison_summary.csv`, `figures/fig11`):

| Mesh `h` (mm) | Comparison | `n` | Mean (µm) | Median (µm) | P95 (µm) | Max (µm) |
|---:|---|---:|---:|---:|---:|---:|
| 0.100 | `P1 vertex-avg` vs `Local Poly3` | 25 | 0.477 | 0.401 | 0.852 | 1.089 |
| 0.050 | `P1 vertex-avg` vs `Local Poly3` | 25 | 0.108 | 0.099 | 0.176 | 0.252 |
| 0.100 | `P1 vertex-avg` vs `P2 quadratic FEM` | 25 | 6.921 | 5.711 | 14.779 | 18.157 |
| 0.050 | `P1 vertex-avg` vs `P2 quadratic FEM` | 25 | 7.378 | 5.546 | 18.548 | 20.275 |

Local polynomial reconstruction of the P1 potential tracks P1 vertex-averaged gradient recovery within `0.48 µm` (`h = 0.100`) and `0.11 µm` (`h = 0.050`), confirming that vertex averaging does not introduce large postprocessing bias relative to the underlying P1 nodal potential. By contrast, upgrading the PDE discretization itself from P1 to P2 shifts minima by `~6.9–7.4 µm` (still `~14×` smaller than the `~103 µm` ML MAE).

---

## 6. Experiment E — Unmodified `mlp.joblib` on Refined FEM Inputs

Evaluating the existing `mlp.joblib` (trained on `0.500 mm` data, NOT retrained) across resolutions (`results/refined_input_ml/mlp_refined_input_summary.csv`, `figures/fig05`):

| Input Mesh | Valid `n` | MAE (stratified, µm) | MAE (pop-weighted, µm) | RMSE (µm) | Mean 2D Vec Err (µm) | Mean `R²` | Pred Shift vs Orig (µm) | Wilcoxon `p` vs Orig |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_0.500mm` | 200 | 108.537 | 100.288 | 137.167 | 170.132 | 0.7597 | 0.000 | 1.000 |
| `0.100mm` | 200 | 108.214 | 100.305 | 136.227 | 169.512 | 0.7630 | 8.821 | 0.977 |
| `0.050mm` | 200 | 108.214 | 100.328 | 136.210 | 169.498 | 0.7631 | 8.816 | 0.966 |
| `0.025mm` | 200 | 108.202 | 100.306 | 136.218 | 169.509 | 0.7630 | 8.817 | 0.854 |

Even across `orig_0.500 -> 0.0125 mm` on the 10-config Exp C subset, MAE stays `99.31 -> 98.98 -> 99.22 -> 99.15 -> 99.26 µm`. Thus, mesh discretization uncertainty (`~2–38 µm` input shift) is negligible relative to the `~100–108 µm` inverse-regression error arising from the underdetermined `6 -> 8` mapping.

---

## 7. Experiment F — Expanded Forward Consistency (`N = 100` Repro & `N = 1,000`)

1. **100-Config Reproduction (`repro_100_summary.json`)**: `test_split_first_100` at historical `h = 0.500 mm` (`2ad37a6`) matches the manuscript to **every printed digit**: mean `84.786605 µm`, median `68.877023 µm`, P95 `212.973146 µm`, max `536.915770 µm` (`100/100` accepted). At `h = 0.100 mm`: mean `85.065015 µm`, median `69.450584 µm`, P95 `195.319930 µm`, max `475.043486 µm`.
2. **Expanded `N = 1,000` Held-Out Study (`seed = 20260202`, `tables/forward_consistency_h0500_vs_h0100.csv`, `figures/fig06`)**:
   - **Acceptance**: **`1,000 / 1,000` (100.0%)** reproduced 3 accepted minima on both `h = 0.100 mm` and `h = 0.500 mm` (`0` solver failures, `0` separation rejections). `27` configs (`29/8,000` coordinates = `0.36%`) had raw predictions slightly beyond `±500 µm` (max `568.09 µm`).
   - **Matched-minimum errors at `h = 0.100 mm` (95% configuration-bootstrap CI)**: mean **`85.21 µm`** `[81.39, 89.34]`, median **`67.68 µm`** `[64.82, 69.93]`, RMS **`113.99 µm`** `[105.77, 122.59]`, P90 **`163.52 µm`** `[153.56, 173.05]`, P95 **`212.63 µm`** `[198.11, 227.58]`, P99 **`414.53 µm`** `[325.20, 471.07]`, max **`820.77 µm`**.
   - **Correlations**: Forward error correlates inversely with original minimum separation (`Spearman rho = -0.4612, p = 7.98e-54`) and is nearly orthogonal to geometric MAE (`rho = -0.0883`), confirming that large geometric errors often lie along near-nullspace modes of the forward map.

---

## 8. Experiment G — Forward Consistency Under Measurement Noise (`N = 100` × noise)

From `tables/noisy_forward_summary.csv` (`1,500` total FEM evaluations, **100.0% accepted**, `0` failures, `figures/fig07`):

| Perturbation | `n` | Geom MAE (µm) | Geom RMSE (µm) | Fwd vs Clean Mean (µm) | Fwd vs Clean P95 (µm) | Fwd vs Noisy Mean (µm) |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian `σ = 0 µm` | 100 | 103.38 | 134.35 | 82.49 | 187.97 | 82.49 |
| Gaussian `σ = 5 µm` | 300 | 103.49 | 134.43 | 83.15 | 191.49 | 82.74 |
| Gaussian `σ = 10 µm` | 300 | 103.53 | 134.39 | 83.93 | 193.05 | 82.65 |
| Gaussian `σ = 25 µm` | 300 | 104.58 | 135.91 | 90.89 | 189.37 | 83.20 |
| Gaussian `σ = 50 µm` | 300 | 106.66 | 137.85 | 107.06 | 198.87 | 83.26 |
| Common-mode `+10 µm` | 100 | 103.88 | 134.87 | 84.29 | 204.29 | 82.80 |
| Common-mode `+25 µm` | 100 | 106.19 | 137.61 | 92.24 | 220.24 | 84.06 |

---

## 9. Experiment H — Acceptance Rate & Applicability Domain

- **Historical audit**: Rejected CSVs were not retained in Git; however, merged seed blocks (`9,995/10,000`, `20,000/20,000`, `2,000/2,000`, `19,979/20,000`) imply `~99.95%` empirical acceptance.
- **Independent fixed 1,000-proposal ensemble (`seed = 20260204`)**: **1,000 / 1,000 accepted (100.0%)** at BOTH `h = 0.100 mm` and `h = 0.500 mm` (95% Wilson CI `[99.62%, 100.0%]`, Clopper–Pearson `[99.63%, 100.0%]`, `0` rejections across all failure categories, `McNemar exact p = 1.0`). Within `|Δx_i|, |Δy_i| <= 500 µm`, electrode gaps exceed `20 mm` and the three-minimum quasi-octupole topology is essentially universal.

---

## 10. Experiment I — Additional Physical Observables (Opposite-Phase Quadrupole)

- **Feasibility & Factorization Reuse**: On all `200` Experiment A configurations at `h = 0.100 mm`, **`200 / 200` (100%)** produced `1` accepted opposite-phase quadrupole minimum `(x_opp, y_opp)` alongside `3` in-phase minima (`results/additional_observables/additional_observables_200.parquet`, `figures/fig10`). Reusing the LU factorization cut the additional solve to **`0.0119 s`** average (`8.08 s` total per dual-mode evaluation).
- **Opposite-phase mesh stability (`50` configs, `0.100 -> 0.050 mm`)**: Mean discrepancy **`0.087 µm`**, median `0.080 µm`, P95 `0.182 µm`, max `0.199 µm` — **35× tighter** than in-phase minima due to steep quadrupole field gradients (`λ_1 ∈ [3.88, 4.99] × 10^8 V²/m⁴`).
- **Negative / cautionary finding on `Ψ_min`**: At the RF null `E = 0`, `opp_min_psi` vanishes to floating-point roundoff (median `6.16 × 10^-32 V²/m²`) and is **uninformative numerical noise**; only `(x_opp, y_opp)` and curvature eigenvalues (`eig1, eig2`) are physically meaningful observables.
- **Bulk pipeline**: `generate_additional_observables_bulk.py` is ready for `5,000+` configurations (`~111 min` estimated on 6 cores) preserving the `test_size=0.2, random_state=42` split.

---

## 11. Supplementary Material Examples

Full FEM field snapshots (`.npz`) and effective-potential maps (`figures/fig09_supplementary_potential_maps.pdf`) were generated for documented typical (`sample_id = 937`, `min_sep = 6.37 mm`, `0.100->0.050 mm` mean shift `1.17 µm`) and challenging (`sample_id = 49256`, `min_sep = 1.57 mm`, `0.050->0.025 mm` shift `17.77 µm`; plus near-threshold `sample_id = 8395`, `min_sep = 0.77 mm`, `0.100->0.050 mm` shift `16.66 µm`).

---

## 12. Limitations & Conclusions

1. **Same-solver scope**: Refinement (`0.500 -> 0.0125 mm`), P2 quadratic FEM, and local polynomial fits validate internal discretization behavior within `gmsh + scikit-fem`; they do **not** constitute independent external-solver validation or experimental verification.
2. **2D electrostatic idealization**: Endcap axial fields, 3D fringing, RF phase mismatch, and ion micromotion are outside the 2D Laplace model.
3. **Conclusions**: Numerical mesh discretization uncertainty (`~2–3.5 µm` typical across `0.100–0.025 mm`, `~26.5 µm` between historical `0.500 mm` and `0.100 mm`) is small relative to the `~103 µm` inverse-regression MAE and `~85 µm` forward-consistency error; the three-minimum diagnostic has `~100%` (`> 99.6%` lower 95% CI) acceptance across `±500 µm`; `mlp.joblib` degrades smoothly up to `σ = 50 µm` noise; and opposite-phase quadrupole driving provides a well-converged (`0.087 µm`) 2D observable at `12 ms` marginal linear-solve cost for subsequent 8-input ML studies.
