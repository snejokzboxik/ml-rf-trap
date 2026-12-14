# Stage 2: FEM Numerical Validation, Mesh Convergence, Forward Consistency, and Additional Physical Observables (`PHYSSCR-159168`)

This directory contains the reproducible Stage 2 numerical FEM validation campaign for the Major Revision of **Machine-Learning-Based Estimation of Electrode Displacements in a Quadrupole Ion Trap** (Physica Scripta, `PHYSSCR-159168`), executed on branch `revision/stage-02-fem-validation`.

## Directory Structure

- `configs/`: Workstation hardware/software inventory (`hardware_env.json`), optimal per-mesh worker configuration (`optimal_workers.json`), and deterministic cohort/noise/proposal tables (`exp_a_selected_200.csv`, `exp_c_selected_10.csv`, `exp_d_selected_25.csv`, `exp_f_selected_1000.csv`, `exp_g_*.csv`, `exp_h_proposed_1000.csv`, `provenance_audit_30.csv`).
- `scripts/`: Parallel FEM engine (`fem_core.py`), single-writer SQLite WAL checkpoint manager (`checkpoint_db.py`), Windows `spawn`-safe persistent worker (`worker.py`), standalone resumable CLI runner (`run_campaign.py`), benchmarks & crash-recovery pilot (`benchmark_and_pilot.py`), cohort selector (`select_configs.py`), experiment runners (`select_and_run_exp_c.py`, `run_exp_e_refined_ml.py`, `exp_f_repro_100.py`, `interp_comparison.py`, `mesh_provenance_audit.py`, `diagnose_residual_discrepancy.py`, `generate_additional_observables_bulk.py`), and analysis/plotting (`export_and_analyze.py`, `plot_figures.py`).
- `tests/`: Stage 2 unit and integration test suite (`test_stage02.py`).
- `checkpoints/`: SQLite WAL task database (`stage02.sqlite`, excluded from GitHub due to size; retained locally and in final archive).
- `results/`: Compact configuration-level Parquet & CSV datasets for all experiments.
- `supplementary_examples/`: Selected `.npz` full-field snapshots for typical, near-threshold, and largest-discrepancy supplementary cases (excluded from GitHub if binary/large; included in final archive).
- `figures/`: 13 publication-quality vector `.pdf` figures and 300-dpi `.png` previews.
- `tables/`: Manuscript-ready CSV summary tables.
- `logs/`: Execution logs and forced crash-recovery verification (`crash_recovery_test.json`).
- **Reports**: `REPORT.md`, `PERFORMANCE_REPORT.md`, `MESH_PROVENANCE_AUDIT.md`.

## Reproducible & Resumable CLI Commands

Activate or use `.venv\Scripts\python.exe` from the repository root:

```powershell
# 1. Check live progress across all experiments
.venv\Scripts\python revision/stage_02/scripts/run_campaign.py --status

# 2. Start or resume a specific experiment (automatically recovers 'running' tasks and skips 'completed')
.venv\Scripts\python revision/stage_02/scripts/run_campaign.py --experiment exp_b_mesh_conv --mesh-mm 0.100 --workers 6
.venv\Scripts\python revision/stage_02/scripts/run_campaign.py --experiment exp_b_mesh_conv --mesh-mm 0.050 --workers 6
.venv\Scripts\python revision/stage_02/scripts/run_campaign.py --experiment exp_b_mesh_conv --mesh-mm 0.025 --workers 3

# 3. Run all remaining experiments or adjust worker count on restart
.venv\Scripts\python revision/stage_02/scripts/run_campaign.py --experiment exp_f_forward_1000 --workers 4

# 4. Retry any failed tasks
.venv\Scripts\python revision/stage_02/scripts/run_campaign.py --experiment exp_b_mesh_conv --retry-failed --workers 6

# 5. Export intermediate/final Parquet & CSV tables and regenerate all figures
.venv\Scripts\python revision/stage_02/scripts/export_and_analyze.py
.venv\Scripts\python revision/stage_02/scripts/plot_figures.py

# 6. Run extensible bulk opposite-phase 8-input/8-output generator (e.g. 4,000 train + 1,000 test)
.venv\Scripts\python revision/stage_02/scripts/generate_additional_observables_bulk.py --n-train 4000 --n-test 1000 --workers 6
```
