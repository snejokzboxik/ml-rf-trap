# Stage 3 — Extended Physical Observables & Inverse ML Reconstruction (`PHYSSCR-159168`)

Stage 3 provides extended observables for *Machine-Learning-Based Estimation of Electrode Displacements in a Quadrupole Ion Trap* (Physica Scripta, `PHYSSCR-159168`) on Git branch `revision/stage-03-extended-observables`.

## Directory Layout

- `configs/`: Workstation inventory (`hardware_env.json`), pinned environment (`requirements_freeze.txt`), deterministic `5,000`-configuration cohort (`selected_5000.csv`, `selection_meta.json`), and nested learning-curve indices (`learning_curve_subsets.json`).
- `scripts/`:
  - `stage3_common.py`: Physical W-to-F transform, metrics, `10,000`-resample paired bootstrap, estimator builders, atomic I/O.
  - `select_stage3_dataset.py`: Deterministic `4,000` train / `1,000` test selection from the `random_state=42` split (`seed=20260301`).
  - `fem_observables.py`, `stage3_fem_worker.py`, `stage3_checkpoint.py`, `run_stage3_fem.py`: Persistent Windows `spawn` pool FEM runner (`h=0.100 mm`) with LU reuse for opposite-phase driving and polar-angle-aligned Hessian extraction.
  - `run_pilot_and_validate.py`: Overlap verification vs Stage 2, curvature mesh-stability check (`0.100` vs `0.050 mm`), worker scaling, and forced crash-recovery test.
  - `run_ml_experiments.py`: Checkpointed `MLP-6`, `MLP-8`, `MLP-10`, `MLP-16`, `MLP-16-log`, `MLP-6-hist-500`, `MLP-6-orig-full`, `Ridge`, `Random Forest`, training-only hyperparameter check, and `60`-fit learning curves.
  - `run_statistical_analysis.py`: Paired `10,000`-resample bootstrap (`seed=159168`), seed variability, F/W component metrics, and separation-stratified tables.
  - `run_noise_and_ablation.py`: `20`-realization Gaussian coordinate noise (`0..50 µm`), common-mode bias (`10..50 µm`), synthetic relative curvature sensitivity (`0..10%`), orthogonal 8D physical symmetry-mode decomposition, observable redundancy diagnostic, and feature ablations.
  - `plot_figures.py`: Generates all `11` vector `.pdf` figures, `300`-dpi `.png` previews, and figure `.csv` exports.
- `datasets/`: Frozen `extended_observables_5000.{parquet,csv}` and SHA-256 `dataset_manifest.json`.
- `results/`, `tables/`, `figures/`, `logs/`, `tests/`, `checkpoints/`.
- **Reports**: `REPORT.md`, `FEM_REPORT.md`, `ML_REPORT.md`, `STATISTICAL_REPORT.md`, `PERFORMANCE_REPORT.md`.

## Reproducible & Resumable CLI Commands

Execute from repository root with `.venv\Scripts\python.exe`:

```powershell
# 1. Freeze deterministic 5,000-configuration selection & learning-curve subsets
.venv\Scripts\python revision/stage_03/scripts/select_stage3_dataset.py

# 2. Run pilot validation & crash-recovery verification
.venv\Scripts\python revision/stage_03/scripts/run_pilot_and_validate.py

# 3. Start or resume the 5,000-config parallel FEM campaign (workers=6)
.venv\Scripts\python revision/stage_03/scripts/run_stage3_fem.py --workers 6
.venv\Scripts\python revision/stage_03/scripts/run_stage3_fem.py --status
.venv\Scripts\python revision/stage_03/scripts/run_stage3_fem.py --export-only

# 4. Run full ML comparison, baselines, HP check & learning curves
.venv\Scripts\python revision/stage_03/scripts/run_ml_experiments.py --rf-jobs 4

# 5. Run 10,000-resample paired bootstrap & component/separation statistics
.venv\Scripts\python revision/stage_03/scripts/run_statistical_analysis.py

# 6. Run noise robustness, synthetic curvature sensitivity & physical mode ablations
.venv\Scripts\python revision/stage_03/scripts/run_noise_and_ablation.py

# 7. Generate all 11 vector PDF figures and figure CSVs
.venv\Scripts\python revision/stage_03/scripts/plot_figures.py

# 8. Verify all repository, Stage 2, and Stage 3 tests
.venv\Scripts\python -m pytest -v tests/ revision/stage_02/tests/test_stage02.py revision/stage_03/tests/test_stage03.py
```
