# Stage 3 Computational Performance & Checkpointing Report (`PHYSSCR-159168`)

## 1. Workstation Hardware & Threading Configuration

From `revision/stage_03/configs/hardware_env.json`:

- **OS**: Windows 11 Pro (`10.0.26300`, AMD64)
- **CPU**: AMD Ryzen 5 7430U (`6` physical cores / `12` logical threads)
- **RAM**: `15.425 GB` total (`~70 GB` free SSD space)
- **Python**: `3.12.15` (`.venv`, see `configs/requirements_freeze.txt`)
- **BLAS / OpenMP Pinning**: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, plus `threadpoolctl.threadpool_limits(1)` and `Gmsh General.NumThreads=1, Mesh.MaxNumThreads2D=1` per worker.

## 2. Parallel Worker Scaling & Resource Consumption

Benchmark on `12` dual-mode configurations (`h = 0.100 mm`, `logs/pilot_validation.json`):
- `workers = 4`: `25.481 s` wall (`28.26 configs/min`), peak worker RSS `773.2 MB`, `69.3%` system RAM.
- **`workers = 6` (Selected)**: `21.822 s` wall (`32.99 configs/min` including spawn/Gmsh init), peak worker RSS `584.3 MB`, `66.8%` system RAM.

Across the full `5,000`-configuration FEM campaign (`workers = 6`, `35,222` nodes / `68,439` triangles average):
- **Wall-clock time**: `9,285.86 s` (**`2.58 hours`**).
- **Summed worker CPU time**: `54,902.234 s` (**`15.25 CPU-hours`**).
- **Sustained dual-mode throughput**: **`32.31` dual-mode configs/min** (`mean_t_total_s = 10.976 s`, `median = 9.524 s`).
- **Component timings (mean)**: Meshing `4.821 s`, Stiffness assembly `0.223 s`, SuperLU factorization `0.392 s`, In-phase solve `0.0172 s`, In-phase minima/Hessians `2.657 s`, **Opposite-phase LU-reused solve `0.0212 s`**, Opposite-phase minimum/Hessian `2.822 s`.
- **Peak Memory**: Mean worker RSS `701.9 MB`, 95th percentile `1,541.9 MB`, max `2,089.0 MB` (`max RAM 15.17 / 15.425 GB` at campaign end, zero OOM crashes or task failures).

## 3. Machine-Learning Campaign Runtime (`stage03_ml.sqlite`)

Summed sequential runtime across `142` checkpointed ML fits (`716.18 s = 11.94 min`):
- `primary` (`30` MLPs across 6 feature sets × 5 seeds): `300.87 s`
- `learning_curve` (`60` MLPs across `N = 250..4,000`): `206.15 s`
- `hp_inner_val` (`24` candidate MLPs): `136.24 s`
- `baseline` (`4` Ridge + `20` RF with `n_jobs = 4`): `45.94 s`
- `hp_optimized_eval` (`4` refit MLPs): `26.98 s`

**Total Stage 3 Compute Wall Time**: `~2.9` hours (FEM `2.58 h` + ML/Bootstrap/Noise/Figures `~0.3 h`).

## 4. Checkpointing & Crash-Recovery Verification

- **FEM Checkpointing (`checkpoints/stage03_fem.sqlite`, `20.14 MB`)**: Single-writer SQLite WAL tracking `task_key`, `config_id`, `protocol_version`, `mesh_mm`, `drive_mode`, `state`, `solver_status`, `retry_count`, `finished_at`, `runtime_seconds`, `result_json`, and atomic `progress.json` snapshots.
- **ML Checkpointing (`checkpoints/stage03_ml.sqlite`, `0.17 MB`)**: Keyed by `(dataset_sha256[:12], experiment, model_family, feature_set, n_train, seed, tag)`.
- **Forced Crash-Recovery Proof (`logs/crash_recovery_test.json`)**: On `12` pilot tasks (`workers = 3`), parent + child processes were forcibly killed (`taskkill /F /T`) after `6 / 12` completions (`6` left in `running`). Re-registering inserted `0` duplicates; resuming recovered all `6` interrupted tasks back to `pending`, skipped the `6` completed tasks, reached `12 / 12` (`0` failed), and yielded `0.0 µm` max difference vs fresh execution.
