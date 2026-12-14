# Mesh Provenance Audit and Residual Discrepancy Diagnosis (`PHYSSCR-159168`)

## Executive Summary

A forensic audit of the repository Git history, configuration metadata, and 30 configurations stratified across all four source-seed groups in `validation_results/generated_dataset_merged_51974/synthetic_clean_ml.csv` (`N = 51,974`) **definitively establishes** that:

1. **All 51,974 configurations across all four source-seed groups** (`20260721`, `20260723`, `20260725`, and `31415`) were generated using the **historical `2ad37a6` (`h = 0.500 mm`) mesh settings**, NOT `h = 0.100 mm`.
2. Recomputing those 30 configurations with the `2ad37a6` settings (`central_mesh_size_m = 500 µm`, `electrode_boundary_mesh_size_m = 500 µm`, `outer_mesh_size_m = 2.0 mm`, `Mesh.MeshSizeMin = 250 µm`, `Mesh.MeshSizeMax = 2.0 mm`, ~3,990 nodes / ~7,370 triangles) reproduces the stored dataset minima to **machine-level solver/optimizer precision** (maximum discrepancy across all 30 × 3 = 90 minima: **`5.53 × 10^-8 µm`**).
3. Recomputing the same 30 configurations with the current `104eb11` / manuscript `h = 0.100 mm` settings (~35,220 nodes / ~68,435 triangles) yields a systematic shift of **24.9–34.3 µm** mean (up to **73.3 µm** max) relative to the stored dataset minima.
4. **Repository timeline explanation**: The dataset (`754df3b`, Aug 4, 2026) and trained MLP (`2ad37a6`, Aug 4, 2026) were produced with the `h = 0.500 mm` codebase. Nearly two months later, commits `76c82f9` (Sep 28, 2026) and `104eb11` (Oct 5, 2026) tightened `MeshSizeMin/Max` (`100 µm` / `1.0 mm`) and reduced `PRACTICAL_CENTRAL_MESH_SIZE_M` and `REAL_ELECTRODE_BOUNDARY_MESH_SIZE_M` from `500 µm` to `100 µm` in `src/rf_trap_forward/`, **without regenerating `synthetic_clean_ml.csv` or retraining `mlp.joblib`**.
5. **Impact on forward consistency, acceptance rate, and ML accuracy**:
   - **Original 100-config closed-loop check**: `test_split_first_100` under `2ad37a6` (`h = 0.500 mm`) reproduces all four manuscript figures to every printed decimal place (`mean = 84.786605 µm`, `median = 68.877023 µm`, `P95 = 212.973146 µm`, `max = 536.915770 µm`); at `h = 0.100 mm`, the same 100 predictions give `mean = 85.065015 µm`, `median = 69.450584 µm`, `P95 = 195.319930 µm`, `max = 475.043486 µm`.
   - **Expanded 1,000-config forward consistency (Exp F)**: `1000/1000` accepted on both meshes; `h = 0.500 mm` gives mean `84.164 µm` (95% CI `[80.32, 88.39]`) vs `h = 0.100 mm` mean `85.209 µm` (95% CI `[81.39, 89.34]`) — a negligible ~1.0 µm difference well within bootstrap uncertainty.
   - **Acceptance rate (Exp H, 1,000 independent uniform proposals)**: `1000/1000` (`100.0%`) accepted on BOTH `h = 0.500 mm` and `h = 0.100 mm` (`McNemar exact p = 1.0`).
   - **Existing MLP accuracy (Exp E, 200 stratified configs)**: Unmodified `mlp.joblib` achieves nearly identical accuracy on `0.500 mm` original inputs (`108.537 µm` stratified / `100.288 µm` pop-weighted) and `0.100 mm` inputs (`108.214 µm` stratified / `100.305 µm` pop-weighted, Wilcoxon `p = 0.977`).
6. **Origin of the ~2–4 µm (typical) / ~8–17 µm (near-threshold) residual discrepancy between refined meshes (`0.100 -> 0.050 -> 0.025 mm`)**:
   - **Minimum-localization tolerance (`L-BFGS-B`) contributes `0.0000 µm`** (`< 4 × 10^-14 µm` vs tightened optimizer or exact analytical triangle cell-zero root).
   - **Decoupled boundary/outer mesh holding contributes a ~6 µm floor on near-threshold cases**: refining `0.050 -> 0.025 mm` with `electrode = 0.100 mm` and `MeshSizeMax = 1.0 mm` fixed gave `8.37 µm` mean (`17.77 µm` max across 10 Exp C cases), whereas **coupled global refinement** (`electrode = central = h`, `outer = 10h`) dropped the `0.050 -> 0.025 mm` discrepancy 3.5× to **`2.38 µm` mean** (`4.06 µm` max; `1.36 µm` mean on typical cases).
   - **P1 element discretization & vertex-averaged gradient recovery** dominates the remaining mesh-sensitivity: replacing P1 with quadratic **P2 FEM (`ElementTriP2`)** cuts the `0.100 -> 0.050 mm` median shift on typical configs 4× (`1.82 -> 0.48 µm`), while switching only the Gmsh triangulation algorithm (`Algorithm 6` Frontal-Delaunay vs `Algorithm 5` Delaunay) at fixed `h = 0.050 mm` shifts P1 minima by `25.75 µm` mean (`4.81 µm` typical median), reflecting flat-well sensitivity (`|E| ~ 0`) to P1 triangle orientation.

---

## 1. Source-Seed Structure of `synthetic_clean_ml.csv`

Inspection of `validation_results/generated_dataset_merged_51974/synthetic_clean_ml.csv` (`51,974` rows) reveals four contiguous/merged source-seed blocks (`src/rf_trap_forward/merge_datasets.py`):

| Seed | `sample_id` Range(s) | Row Count | Implied Proposed Batch & Rejection Notes |
|---|---|---:|---|
| `20260721` | `1..5000` and `25001..29995` | 9,995 | Two 5,000-proposal blocks merged (`5` rejected in second block, ~99.95% clean) |
| `20260723` | `5001..25000` | 20,000 | 20,000/20,000 clean (100.0% in block) |
| `20260725` | `29996..31995` | 2,000 | 2,000/2,000 clean (100.0% in block) |
| `31415` | `31996..51974` | 19,979 | 19,979 out of 20,000 (~99.90% clean; 21 missing vs 20k) |

---

## 2. Git History and Configuration Archaeology

- **Commit `2ad37a6` (2026-08-04 22:51:22 +0300 — "Initial clean publication-ready release")**:
  - `src/rf_trap_forward/real_scale.py`: `REAL_ELECTRODE_BOUNDARY_MESH_SIZE_M = 0.50e-3` (500 µm), `REAL_COARSE_MESH_SIZES_M[0] = 2.0e-3` (2.0 mm).
  - `src/rf_trap_forward/synthetic_dataset.py`: `PRACTICAL_CENTRAL_MESH_SIZE_M = 500.0e-6` (500 µm).
  - `src/rf_trap_forward/mesh.py`: `Mesh.MeshSizeMin = 0.5 * min(central, electrode) = 250 µm`, `Mesh.MeshSizeMax = outer = 2.0 mm`.
  - `docs/figures/article_fem_connections_metadata.json` & `docs/figures/generate_article_figures.py`: explicitly record `central_mesh_size_m = 0.0005` (`500 µm`), `node_count = 3996`, `triangle_count = 7384` for `sample_id = 1`.
- **Commit `754df3b` (2026-08-04 23:26:47 +0300 — "Add final merged ML dataset")**:
  - Committed `validation_results/generated_dataset_merged_51974/synthetic_clean_ml.csv` (51,974 rows) generated under `2ad37a6`.
- **Commit `76c82f9` (2026-09-28 22:09:10 +0300 — "Set Gmsh mesh size bounds")**:
  - Hardcoded `GMSH_MESH_SIZE_MIN_M = 1.0e-4` (100 µm) and `GMSH_MESH_SIZE_MAX_M = 1.0e-3` (1.0 mm) in `src/rf_trap_forward/mesh.py`.
- **Commit `104eb11` (2026-10-05 23:03:48 +0300 — "Reduce practical FEM mesh targets to 100 um")**:
  - Updated `PRACTICAL_CENTRAL_MESH_SIZE_M` and `REAL_ELECTRODE_BOUNDARY_MESH_SIZE_M` to `100.0e-6` (100 µm = 0.10 mm) in `real_scale.py`, `synthetic_dataset.py`, `closed_loop_inverse.py`, `absolute_validation.py`, `closed_loop_comparison.py`, and `verify_export_row_fem.py` — **without regenerating `synthetic_clean_ml.csv`, retraining `mlp.joblib`, or re-running the 100-config closed-loop numbers in the Russian manuscript**.

---

## 3. 30-Configuration Audit Across All Four Source Seeds (`exp_prov_30`)

Using fixed seed `20260206` (`revision/stage_02/configs/provenance_audit_30.csv`), 30 configurations were sampled across all seed blocks (`20260721_part1`: 4, `20260721_part2`: 4, `20260723`: 8, `20260725`: 6, `31415`: 8) and recalculated under:
1. `hist_2ad37a6` (`central = 0.500 mm`, `electrode = 0.500 mm`, `outer = 2.0 mm`, `MeshSizeMin = 0.250 mm`, `MeshSizeMax = 2.0 mm`)
2. `curr_104eb11` (`central = 0.100 mm`, `electrode = 0.100 mm`, `outer = 2.0 mm` clamped by `MeshSizeMax = 1.0 mm`, `MeshSizeMin = 0.100 mm`)
3. `interm_76c82f9` (2 per seed: `central = 0.500 mm`, `electrode = 0.500 mm`, `MeshSizeMin = 0.100 mm`, `MeshSizeMax = 1.0 mm`)

From `revision/stage_02/tables/mesh_provenance_by_seed.csv`:

| Mesh Setting | Seed Block | `n` | Mean Nodes | Mean Triangles | Mean Discrepancy vs Stored (µm) | Max Discrepancy vs Stored (µm) |
|---|---|---:|---:|---:|---:|---:|
| `hist_2ad37a6` (`0.500 mm`) | `20260721_part1` | 4 | 3,989.5 | 7,371.0 | `1.77 × 10^-8` | `3.76 × 10^-8` |
| `hist_2ad37a6` (`0.500 mm`) | `20260721_part2` | 4 | 3,991.8 | 7,375.5 | `8.54 × 10^-9` | `3.12 × 10^-8` |
| `hist_2ad37a6` (`0.500 mm`) | `20260723` | 8 | 3,986.4 | 7,364.8 | `1.54 × 10^-8` | `5.53 × 10^-8` |
| `hist_2ad37a6` (`0.500 mm`) | `20260725` | 6 | 3,989.5 | 7,371.0 | `8.82 × 10^-9` | `4.80 × 10^-8` |
| `hist_2ad37a6` (`0.500 mm`) | `31415` | 8 | 3,994.4 | 7,380.8 | `1.46 × 10^-8` | `5.14 × 10^-8` |
| `curr_104eb11` (`0.100 mm`) | `20260721_part1` | 4 | 35,216.0 | 68,427.0 | `34.26` | `58.95` |
| `curr_104eb11` (`0.100 mm`) | `20260721_part2` | 4 | 35,224.5 | 68,444.0 | `33.67` | `65.69` |
| `curr_104eb11` (`0.100 mm`) | `20260723` | 8 | 35,220.1 | 68,435.3 | `26.95` | `55.41` |
| `curr_104eb11` (`0.100 mm`) | `20260725` | 6 | 35,213.5 | 68,422.0 | `24.94` | `48.36` |
| `curr_104eb11` (`0.100 mm`) | `31415` | 8 | 35,226.8 | 68,448.5 | `33.13` | `73.26` |
| `interm_76c82f9` | All 4 seeds | 8 | 9,319.0 | 17,873.0 | `20.95–44.02` | `72.69` |

**Conclusion**: No heterogeneity exists among the four source datasets. Every source-seed block in `synthetic_clean_ml.csv` was generated with `hist_2ad37a6` (`h = 0.500 mm`).

---

## 4. Consistency of Forward-Consistency (Exp F) and Acceptance-Rate (Exp H) Campaigns

Both large-scale campaigns were executed under **both** `h = 0.500 mm` (`2ad37a6`) and `h = 0.100 mm` (`104eb11`) on identical configuration sets:

### 4.1 100-Config Closed-Loop Reproduction (`repro_100_summary.json`)
| Subset & Mesh | Accepted | Mean (µm) | Median (µm) | P95 (µm) | Max (µm) |
|---|---:|---:|---:|---:|---:|
| Manuscript reported | 100/100 | 84.786605 | 68.877023 | 212.973146 | 536.915770 |
| `test_split_first_100` (`h = 0.500 mm`, `2ad37a6`) | 100/100 | **84.786605** | **68.877023** | **212.973146** | **536.915770** |
| `test_split_first_100` (`h = 0.100 mm`, `104eb11`) | 100/100 | 85.065015 | 69.450584 | 195.319930 | 475.043486 |

### 4.2 1,000-Config Paired Forward Consistency (`tables/forward_consistency_h0500_vs_h0100.csv`)
| Metric | `h = 0.500 mm` (`2ad37a6`) [95% CI] | `h = 0.100 mm` (`104eb11`) [95% CI] |
|---|---|---|
| Accepted 3-minima | 1,000 / 1,000 (100%) | 1,000 / 1,000 (100%) |
| Mean error (µm) | 84.164 [80.316, 88.390] | 85.209 [81.389, 89.340] |
| Median error (µm) | 64.915 [62.646, 67.077] | 67.682 [64.821, 69.932] |
| RMS error (µm) | 114.645 [105.963, 123.660] | 113.987 [105.770, 122.592] |
| 95th percentile (µm) | 207.413 [193.047, 229.912] | 212.632 [198.110, 227.583] |
| Maximum error (µm) | 859.622 [672.179, 859.622] | 820.775 [582.350, 820.775] |

### 4.3 1,000-Config Paired Acceptance Rate (`tables/acceptance_rate_h0500_vs_h0100.csv`)
- Accepted at `h = 0.500 mm`: **1,000 / 1,000 (100.0%)**
- Accepted at `h = 0.100 mm`: **1,000 / 1,000 (100.0%)**
- Paired agreement: `1,000` accepted on both, `0` accepted on one only, `0` rejected on both (`McNemar exact p = 1.0`).

---

## 5. Decomposition of the ~2–4 µm (Typical) / ~8–17 µm (Near-Threshold) Residual Mesh Discrepancy

From `revision/stage_02/tables/residual_discrepancy_decomposition.csv` across the 10 Experiment C configurations (`4` typical + `6` near-threshold/top-discrepancy):

| Factor Tested | All-10 Mean (µm) | All-10 Max (µm) | Typical-4 Mean (µm) | Typical-4 Median (µm) | Interpretation |
|---|---:|---:|---:|---:|---|
| Tightened `L-BFGS-B` (`1e-8 m`, `ftol=1e-15`) at `0.050 mm` | `3.6 × 10^-15` | `3.6 × 10^-14` | `0.000` | `0.000` | Optimizer localization is **exact** (0% contribution). |
| Exact analytical triangle `E_rec = 0` root at `0.050 mm` | `0.000` | `0.000` | `0.000` | `0.000` | Optimizer finds the exact cell-zero root. |
| Decoupled P1 refinement (`0.050 -> 0.025 mm`, fixed `0.100` elec) | `8.372` | `17.765` | `2.101` | `2.103` | Holding electrode/outer mesh creates ~6–8 µm floor on near-threshold cases. |
| **Coupled global P1 refinement** (`0.050 -> 0.025 mm`, `elec=h`, `outer=10h`) | **`2.381`** | **`4.063`** | **`1.361`** | **`1.111`** | 3.5× reduction when boundaries refine jointly! |
| **P2 quadratic FEM** (`0.100 -> 0.050 mm`, decoupled) | `5.202` | `21.866` | `1.328` | **`0.479`** | 4× smaller median shift on typical wells vs P1 (`1.819 µm`). |
| P1 vs P2 at fixed `h = 0.050 mm` | `14.052` | `41.605` | `6.938` | `5.128` | P1 vertex-averaging error in flat quasi-octupole wells. |
| Fixed-`h` Gmsh algorithm switch (`Alg 6` vs `Alg 5`) at `0.050 mm` | `25.752` | `47.915` | `10.186` | `4.814` | Triangulation orientation sensitivity in flat P1 wells. |

---

## 6. Interpretation

The historical 51,974-row dataset and saved MLP are consistent with central and electrode targets of 0.500 mm, an outer target of 2.0 mm and size bounds of 0.250–2.0 mm. The subsequent central target was 0.100 mm with bounds of 0.100–1.0 mm. The mean positional shift between these protocols was approximately 26.5 µm with population weights and 38.1 µm in the stratified sample. The corresponding reconstruction MAEs were 100.29 and 100.30 µm with population weights, or 108.54 and 108.21 µm in the stratified sample (p = 0.98). The forward errors across 1,000 configurations were 84.16 and 85.21 µm.
