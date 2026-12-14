# PHYSSCR-159168 Stage 1 research

This directory contains statistical validation,
measurement-perturbation tests and training-only model comparisons. All scientific
results are measured from the original accepted dataset; no FEM campaign is run.

See [the scientific report](REPORT.md). Use the root README for checks without training. The commands below describe a fresh campaign in a disposable copy.

## Reproduce from the repository root (PowerShell)

```powershell
python -m venv revision/stage_01/environment/.venv
revision/stage_01/environment/.venv/Scripts/python -m pip install -r revision/stage_01/requirements.txt
revision/stage_01/environment/.venv/Scripts/python revision/stage_01/scripts/train_experiments.py all
revision/stage_01/environment/.venv/Scripts/python revision/stage_01/scripts/analyze_experiments.py all
revision/stage_01/environment/.venv/Scripts/python revision/stage_01/scripts/postprocess.py
revision/stage_01/environment/.venv/Scripts/python revision/stage_01/scripts/plot_results.py
$env:PYTHONPATH='src;.'
revision/stage_01/environment/.venv/Scripts/python -m pytest -q tests revision/stage_01/tests --junitxml=revision/stage_01/environment/pytest_results.xml
```

The optional angular-proximity diagnostic is run with
`python revision/stage_01/scripts/analyze_experiments.py angular` after A-I.
No alternative representation is required by the observed clean-data trend;
the report states explicitly whether any alternative fit was performed.

`train_experiments.py A`, `D`, and `E` select individual experiments.
`analyze_experiments.py B`, `C`, `FG`, `H`, and `angular` select analyses.
Each expensive fit and perturbation case has a checkpoint. Existing matching
outputs are reused; use a separately copied output directory for a clean rerun.
Do not change protocol/settings in place and reuse stale checkpoints.
All model fits execute sequentially; BLAS uses one thread and forests two workers.

## Data and units

- Dataset: `validation_results/generated_dataset_merged_51974/synthetic_clean_ml.csv`.
- Saved MLP: `validation_results/inverse_model_merged_51974/mlp.joblib`.
- Initial commit: `5b48e4652b5ca51528f2d00e551017eeb8d04c44`.
- Stored row indices are zero-based; `sample_id` is the dataset's one-based merged
  identifier. Both are saved, along with seed-42 partition membership.
- Models consume/predict metres in native W order. Reported metrics are µm.
- Physical FEM order is `F=-[W3,W1,W4,W2]`. Component labels always follow this
  transform; residual sign is prediction minus truth in the stated frame.
- Coordinate MAE pools eight scalar errors per configuration. Position errors
  are Euclidean norms for four two-dimensional electrode vectors. Percentiles
  labeled `position` pool those four vectors; `absolute_coordinate` pools scalars.
- Bootstrap resamples whole configurations, pairing indices across all models.
  All intervals are marginal percentile intervals, without multiplicity adjustment.
- Primary perturbation tests use original noise-free models, canonical angular
  sorting after perturbation, unchanged truths and no post-prediction clipping.

## Saved outputs and publication

Every figure has PDF, PNG and CSV files with the same stem and is recreated by
`scripts/plot_results.py`. `figures/figure_manifest.json` contains captions.
Configuration arrays use compressed NumPy NPZ (float64), with explicit keys;
no pickle is required to inspect predictions. Models use trusted project joblib.
