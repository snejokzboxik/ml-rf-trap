# Machine-learning estimation of electrode displacements in a quadrupole ion trap

The PHYSSCR-159168 reproducibility release combines the original RF trap workflow and three validation stages. Start with the frozen outputs. No training or field calculation is needed for the checks below. See [REPORT.md](REPORT.md) for numerical provenance, computational costs and limitations. [Original README](README.original.md) retains the historical software instructions. The solver defaults on this branch differ from those used for the main CSV.

## 1. Get the complete checkout

Use a short path on Windows and allow about 3 GB for checkout, Git objects and environments. Run these commands from PowerShell. Use Python 3.12.15 for the Stage 2/3 environment. On Unix use bin/python in place of Scripts/python.

    git -c core.longpaths=true clone --branch revision/final-reproducibility --single-branch https://github.com/snejokzboxik/ml-rf-trap.git rf
    cd rf
    git rev-parse HEAD
    python reproducibility/manifest.py
    python -m venv .venv
    .venv/Scripts/python -m pip install numpy==2.5.5 pandas==3.1.2 matplotlib==3.11.2

[MANIFEST.sha256](MANIFEST.sha256) covers every tracked file except itself. The check hashes Git blobs and checks tracked working changes, avoiding platform-specific CRLF differences. Run it before regenerating files. Use ordinary Python without -O so assertions are enabled. Record the commit hash with any results.

## 2. Verify data, splits, case records and models

    .venv/Scripts/python reproducibility/verify.py --join --plots
    git diff --no-index --ignore-space-at-eol reproducibility/forward100.csv local_outputs/forward100.csv

Expect no differences. The script checks IDs, original split order, membership of the extension, all three SQLite integrity checks, predictions and model paths. Four large Stage 3 random forests are stored as three consecutive parts each. The join option checks their original SHA-256 values and creates missing joblib files without overwriting existing models. Keep the parts for verification. Archived databases are opened read-only. Work in a disposable copy for the stage-specific scripts because they can update checkpoints and exports.

## 3. Read the reconstructed paper results

* local_outputs/table3.csv uses Stage 1 held-out predictions for Ridge, Random Forest and the archived MLP. It verifies all four error metrics against validation_results/inverse_model_merged_51974/metrics.csv.
* local_outputs/table4.csv pools three matched distances per accepted configuration from the Stage 2 replay. [forward100.csv](reproducibility/forward100.csv) follows evaluation order. Join sample_id to the main CSV. Match columns follow the stored assignment order. See match_vs_true in the SQLite JSON for the permutations.
* local_outputs/fig3.png through fig5.png are new plots of the stored data, using the original panel definitions. Figure 5 uses the earlier 29,995-row study. [Figure 6](reproducibility/harmonic_amplitudes.pdf) is available as an archived plot with aggregate statistics. No ten-case reconstruction is claimed.

## 4. Optional direct MLP replay

Only deserialize models from a trusted checkout. In a separate environment using Python 3.12.10, install the Stage 1 pins and compare predictions on all 10,395 cases.

    python -m venv local_outputs/stage1
    local_outputs/stage1/Scripts/python -m pip install -r revision/stage_01/requirements.txt
    local_outputs/stage1/Scripts/python reproducibility/verify.py --predict

## 5. Inspect the validation studies

1. [Stage 1](revision/stage_01/README.md) contains statistical analyses, noise and bias, learning curves and bootstrap intervals. See scripts/analyze_experiments.py, postprocess.py and plot_results.py. For a full campaign, some intermediate arrays require regeneration.
2. [Stage 2](revision/stage_02/README.md) documents FEM convergence, acceptance, forward checks and measurement errors. The archived database supplies scripts/export_and_analyze.py and scripts/plot_figures.py. The 100-case protocol is in scripts/exp_f_repro_100.py. Read the [mesh audit](revision/stage_02/MESH_PROVENANCE_AUDIT.md) before interpreting default settings.
3. [Stage 3](revision/stage_03/README.md) documents observable selection, ML and statistics. Use the existing datasets, predictions and joined models. The analysis entry points are scripts/run_statistical_analysis.py, scripts/run_noise_and_ablation.py and scripts/plot_figures.py. Use the respective configs/requirements_freeze.txt for each FEM stage.

For stage scripts set $env:PYTHONPATH='src;.' from the root and use the matching interpreter. The linked READMEs also describe full campaigns, which can be expensive. Historical reports describe the individual studies. Use the root report for the consolidated timing and file inventory.
