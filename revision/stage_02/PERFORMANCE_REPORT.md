# Stage 2 Computational Performance and Checkpointing Report (`PHYSSCR-159168`)

## 1. Workstation Hardware & Software Environment

Recorded in `revision/stage_02/configs/hardware_env.json`:

- **OS**: Windows 11 Pro (`10.0.26300`, AMD64)
- **CPU**: AMD Ryzen 5 7430U with Radeon Graphics (**6 physical cores / 12 logical threads**)
- **RAM**: **15.425 GB** total (`10.708 GB` available at campaign start)
- **Disk**: `475.75 GB` total (`90.72 GB` free)
- **Python**: `3.12.15` (`.venv`)
- **Core Libraries**: `gmsh 4.15.2`, `scikit-fem 12.0.2`, `numpy 2.5.5`, `scipy 1.18.1`, `pyamg 5.4.1`, `scikit-learn 1.10.0`, `pandas 3.1.2`, `pyarrow 26.0.1`, `matplotlib 3.11.2`, `psutil 7.2.2`, `threadpoolctl 3.8.0`
- **BLAS / OpenMP Threading**: Explicitly pinned to **single-thread per worker** (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `threadpoolctl.threadpool_limits(1)`) inside `worker.py` and `run_campaign.py` before numerical imports, eliminating BLAS/OpenMP oversubscription across worker processes.

## 2. Bottleneck Discovery & Optimization

Two critical performance/memory bottlenecks in the baseline repository path were identified and resolved without altering numerical results (`max difference <= 2.20e-8 µm` at `h = 0.500 mm`, `6.12e-5 µm` between `direct_splu` and `amg_cg` at `h = 0.025 mm`):

1. **`scikit-fem` `element_finder` 6.69 GiB OOM**: At `h <= 0.100 mm` (`>= 68,415` triangles), `Basis.interpolator()` on the `81 × 81` (`6,561`-point) coarse grid triggered `skfem`'s `_search_all=True` fallback and attempted to allocate a `(2, 68395, 6561)` array (`6.69 GiB`). Replacing it with `matplotlib.tri.Triangulation` + `LinearTriInterpolator` + vectorized triangle seed extraction reduced interpolation to `< 10 ms` and `< 50 MB` while matching `skfem` to `3.33 × 10^-16`.
2. **Persistent Worker Pool & Factorization Reuse**: Replacing per-sample subprocess creation (`_default_fem_worker`) with a Windows `spawn` `ProcessPoolExecutor` keeping one Gmsh session alive per worker eliminated startup overhead. For `h = 0.025 mm` and `0.0125 mm`, `pyamg` smoothed-aggregation AMG + CG (`rtol = 1e-12`, achieving `relative_free_residual < 1e-12`) eliminated sparse LU fill-in spikes. For Experiment I, assembling `K` and factoring once allowed opposite-phase solves in **`0.0119 s`** (`11.9 ms`) average per configuration.

## 3. Parallel Scaling Benchmarks

From `revision/stage_02/tables/hardware_benchmark.csv` (see `figures/fig12_parallel_scaling_performance.pdf`):

| Mesh `h` (mm) | Solver Mode | Workers | Avg Nodes | Avg Triangles | Avg Time/Config (s) | Sustained Throughput (configs/min) | Peak Worker RSS (MB) | Peak System RAM (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.100 | `direct_splu` | 1 | 35,228 | 68,450 | 3.322 | 18.05 | 1,907.1* | 43.2 |
| 0.100 | `direct_splu` | 2 | 35,228 | 68,450 | 4.703 | 22.88 | 479.2 | 47.2 |
| 0.100 | `direct_splu` | 3 | 35,228 | 68,450 | 4.730 | 31.82 | 467.5 | 49.6 |
| 0.100 | `direct_splu` | 4 | 35,228 | 68,450 | 5.634 | 34.42 | 468.9 | 55.0 |
| **0.100** | **`direct_splu`** | **6** | **35,228** | **68,450** | **6.331** | **41.99** | **364.6** | **58.1** |
| 0.050 | `direct_splu` | 1 | 105,143 | 208,281 | 11.131 | 5.39 | 749.4 | 42.7 |
| 0.050 | `direct_splu` | 2 | 105,143 | 208,281 | 14.709 | 7.57 | 497.5 | 45.1 |
| 0.050 | `direct_splu` | 3 | 105,143 | 208,281 | 14.739 | 10.68 | 517.6 | 51.3 |
| 0.050 | `direct_splu` | 4 | 105,143 | 208,281 | 16.595 | 9.88 | 515.9 | 53.1 |
| **0.050** | **`direct_splu`** | **6** | **105,143** | **208,281** | **20.231** | **14.30** | **475.2** | **62.2** |
| 0.025 | `direct_splu` | 1 | 383,894 | 765,782 | 50.370 | 1.19 | 2,322.4 | 47.7 |
| 0.025 | `direct_splu` | 2 | 383,894 | 765,782 | 69.838 | 1.64 | 1,316.9 | 72.0 |
| 0.025 | `amg_cg` | 1 | 383,894 | 765,782 | 45.593 | 1.32 | 2,395.9 | 49.0 |
| 0.025 | `amg_cg` | 2 | 383,894 | 765,782 | 58.719 | 1.94 | 1,318.8 | 73.3 |
| **0.025** | **`amg_cg`** | **3** | **383,894** | **765,782** | **56.398** | **2.18** | **1,317.6** | **77.5** |
| 0.025 | `amg_cg` | 4 | 383,894 | 765,782 | 70.514 | 3.06 | 1,301.2 | 88.1 (rejected >85%) |
| **0.0125** | **`amg_cg`** | **1** | **1,496,775** | **2,991,545** | **211.982** | **0.28** | **6,061.2** | **71.9** |

*\*For `workers=1`, the benchmark ran in the parent process holding pandas/reference dataframes; child worker RSS at `h=0.100 mm` is `365–479 MB`.*

**Selected Parallel Configuration**:
- `h = 0.500 mm` and `0.100 mm`: **6 workers** (`direct_splu`), achieving **~55–60 tasks/min** sustained (100–150/min at `0.500 mm`) at ~58–73% system RAM.
- `h = 0.050 mm`: **6 workers** (`direct_splu`), ~14–16.5 tasks/min at ~62% RAM.
- `h = 0.025 mm`: **3 workers** (`amg_cg`), ~2.8 tasks/min (`77.5–91%` RAM ceiling with OS cache; zero swapping or OOM).
- `h = 0.0125 mm`: **1 worker** (`amg_cg`), `~0.25 tasks/min` (`243.6 s`/config mean), `~6.06 GB` worker RSS (`62–79%` system RAM).

## 4. Campaign Execution Summary (From `progress.json`)

| Experiment | Tasks | Workers | Summed Worker CPU-Time (s) | Approximate Wall Time (min) | Failure Count |
|---|---:|---:|---:|---:|---:|
| `exp_b_mesh_conv` (`0.100, 0.050, 0.025 mm`) | 600 | 6 / 6 / 3 | 18,314.4 | ~86.6 | 0 |
| `exp_c_fine_mesh` (`0.0125 mm`) | 10 | 1 | 2,435.6 | 41.0 | 0 |
| `exp_f_repro_*` (4 × 100 configs) | 400 | 6 | 1,500.6 | ~4.5 | 0 |
| `exp_f_forward_1000` (`0.100 mm`) | 1,000 | 6 | 6,207.6 | ~17.5 | 0 |
| `exp_f_forward_1000_h0500` (`0.500 mm`) | 1,000 | 6 | 1,207.8 | ~3.5 | 0 |
| `exp_h_acceptance_1000` (`0.100 mm`) | 1,000 | 6 | 6,334.6 | ~17.8 | 0 |
| `exp_h_acceptance_1000_h0500` (`0.500 mm`) | 1,000 | 6 | 1,192.9 | ~3.5 | 0 |
| `exp_g_noise` + `exp_g_bias` | 1,400 | 6 | 8,835.0 | ~25.5 | 0 |
| `exp_i_observables` (`0.100` + `0.050 mm`) | 250 | 6 | 2,668.9 | ~7.5 | 0 |
| `exp_prov_30` (30 configs, 3 settings) | 68 | 6 | 231.1 | ~0.8 | 0 |
| **Total SQLite Campaign** | **6,728** | — | **48,928.5** (~13.6 CPU-h) | **~3.5 wall-h** | **0** |

## 5. Checkpointing & Crash-Recovery Verification

- **Architecture**: Single-writer SQLite WAL (`stage02.sqlite`, `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`) with composite primary key `task_key = "{experiment_id}|cfg={id}|h={mesh_mm}|..."` and explicit states (`pending`, `running`, `completed`, `failed`, `pending_retry`), bounded in-flight futures (`max_in_flight = 2 * workers`), and immediate per-task transactional commits plus atomic `.part -> replace` updates to `progress.json`.
- **Forced Crash-Recovery Test (`logs/crash_recovery_test.json`)**:
  - 12 pilot tasks registered (`workers = 3`); parent and all child worker processes recursively killed after 5 completions.
  - Pre-resume DB state: `5 completed`, `6 running`, `1 pending`.
  - Re-registering identical tasks inserted `0` duplicates.
  - Resuming recovered all `6` interrupted `running` tasks back to `pending`, skipped the `5` completed tasks, and completed `12/12` (`12` unique keys) with `0.0 µm` maximum discrepancy vs a fresh un-interrupted evaluation.

## 6. Cost Estimate for Bulk Dataset & Recommendations

- **5,000-configuration 8-input/8-output extension** (`generate_additional_observables_bulk.py` at `h = 0.100 mm`, `workers = 6` with factorization reuse, ~8.08 s/worker = ~45 configs/min): **~111 minutes (~1.85 hours)** wall time.
- **Full 51,974-configuration regeneration at `h = 0.100 mm`** (with Stage 2 persistent-pool engine on this 6-core laptop): ~19.2 hours; on a 16–32 core workstation (~120–240 configs/min): ~3.6–7.2 hours.
- **Historical 51,974-row `h = 0.500 mm` runtime estimate (extrapolated, not measured)**: At `0.500 mm`, our persistent 6-worker engine runs at ~150 tasks/min (~5.8 hours for 51,974 rows), whereas the original per-sample subprocess `_default_fem_worker` (~1.2–1.5 s/sample at `workers = 3`) would have required roughly ~6–8 hours of wall time.
