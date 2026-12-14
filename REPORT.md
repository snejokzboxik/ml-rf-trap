# PHYSSCR-159168 | Reproducibility audit

## Release scope

The main regression results and 100-case forward statistics can be checked directly from archived arrays and task records. The compensation study remains only partially documented. No fields were solved and no estimators were fitted for this audit.

| Source | Public source commit |
|---|---|
| main | 5b48e4652b5ca51528f2d00e551017eeb8d04c44 |
| revision/stage-01-statistical-validation | 762ffba9aaf83be36a2afc39ea2d381a1a5a1ac1 |
| revision/stage-02-fem-validation | 82f40fac4970bdf0b52d0246bc137ae1ea33fc6a |
| revision/stage-03-extended-observables | 8754d24d87dc62e5d65e8aafd8b42847bde51a6a |

The source hashes in this release identify the public history after removal of editorial materials. Short mesh labels such as 2ad37a6 and 104eb11 retain their original meaning in the experiments. Stage 3 descends from Stage 2. This release collects the three stages as a publication snapshot based on main. The original root README is preserved as README.original.md. The snapshot excludes editorial materials, workstation paths and administrative records. Use the root [README](README.md) for reproduction and [manifest](MANIFEST.sha256) for individual file hashes.

## What can be verified

Paths beginning S1, S2 and S3 below refer to revision/stage_01, revision/stage_02 and revision/stage_03. V denotes validation_results.

| Material | Evidence and scope |
|---|---|
| Main data | V/generated_dataset_merged_51974/synthetic_clean_ml.csv, 51,974 unique sample IDs, 27 columns in SI units for lengths. S1/environment/dataset_audit.json records zero duplicate full rows and zero nonfinite inputs. Original generation logs and all rejected proposals are unavailable. |
| Split | S1/results/reproduction/split_indices.csv lists 41,579 training and 10,395 evaluation rows. The evaluation order matches the first 10,395 entries of the seed-42 permutation. row_index starts at zero. Use sample_id for joins. |
| Original model | V/inverse_model_merged_51974/mlp.joblib and metrics.csv, S1/environment/saved_mlp_audit.json, src/rf_trap_forward/inverse_training*.py. Six standardized inputs, eight standardized targets, ReLU layers of 128 and 64 units, Adam, squared error, alpha 0.0001, initial learning rate 0.001, batch 32, seed 42, 15% internal validation, patience 100, maximum 3,000 epochs, 155 completed. The split CSV describes the outer partition. |
| Baselines | The original Ridge and RF fitted objects are unavailable. Model definitions, metrics, S1 refit predictions and a refitted Ridge are present. S1 does not provide fitted RF weights. S1/results also includes hyperparameter searches, learning curves and saved MLPs. |
| Table 3 | Recomputed from S1/results/reproduction/*_predictions.npz. All 12 entries agree with historical metrics within 0.000001 µm. MLP coordinate MAE 102.891015 µm, RMSE 132.217767 µm, maximum 530.827205 µm and mean electrode error 163.537347 µm. |
| Table 4 | S2/scripts/exp_f_repro_100.py, S2/configs/exp_f_repro_100_candidates.json and S2/checkpoints/stage02.sqlite establish a matching replay for the first 100 evaluation IDs at 0.500 mm. All 100 resolved three minima. The 300 pooled distances give mean 84.786605, median 68.877023, P95 212.973146 and maximum 536.915770 µm. See reproducibility/forward100.csv. These are replay records. The original run log is unavailable. The 22-column V/fem_order_prediction_dataset_100 export alone does not contain matched distances. |
| Statistical checks | S1/results, tables and figures contain bootstrap intervals, learning curves, measurement noise, systematic bias, separation and ordering analyses. Entry points are in S1/scripts. |
| FEM and noise | S2/results contains mesh_convergence, fine_mesh_validation, interpolation_comparison, mesh_provenance, refined_input_ml, forward_consistency, noisy_forward_consistency, acceptance_rate and additional_observables. The database includes both 1,000-case mesh series and 1,200 noise plus 200 bias tasks. See S2/tables for summaries. |
| Extension | S3/configs/selected_5000.csv, S3/datasets/extended_observables_5000.csv and Parquet, dataset_manifest.json. All 5,000 IDs link to the original sample, preserving split membership (4,000 train, 1,000 test). These are additional observables on a subset. |
| Extension models | S3/checkpoints/stage03_ml.sqlite records hyperparameters, runtimes and paths for 142 completed fits. All 142 prediction paths and 42 designated model files accounted for, including four split RF files. Other fits have no saved weights. S3/results contains feature comparisons, bootstrap, ablation, noise and learning curves. |
| Paper graphics | reproducibility/verify.py reconstructs Tables 3–4 and Figures 3–5 numerically with new plotting code. Original rendering scripts for Figures 1–6 were not located. The archived harmonic plot is in reproducibility/harmonic_amplitudes.pdf. Table 1 and Table 2 are manuscript settings. Figure 5 retains the five-point metrics in V/learning_curve_merged_29995. The precise historical 29,995-row CSV and its split IDs were not independently identified. Figure 6 lacks its underlying harmonic data. |

The three databases come from the Stage02 FEM Research Results and Stage03 Complete Research Results ZIP archives. Stage 3 fitted files and the campaign logs were recovered from the research checkout. The four RF files are byte streams divided at 48,000,000-byte intervals. The original SHA-256 values are in reproducibility/forests.json. The audit checks each against the concatenated parts. File presence and integrity do not establish numerical equivalence of every optional fit.

### Mesh provenance

The [Stage 2 audit](revision/stage_02/MESH_PROVENANCE_AUDIT.md) tested 30 cases spanning all four source seeds. The 0.500 mm historical central and electrode targets (2ad37a6) reproduced their minima to within 5.53 × 10⁻⁸ µm. The current 0.100 mm defaults give different minima. The coarser protocol also reproduces Table 4. This is strong sample-based provenance evidence. It does not identify the historical package versions or prove every row was generated identically. Check the manuscript mesh description before publication.

### Ten-case compensation

The archived manuscript describes a deterministic subset of the held-out MLP evaluation split. No selector, seed for that operation, ordered IDs, per-case residuals or harmonic arrays were located in the supplied Git histories, original inventory, research checkout or two validation archives. The first 100 forward IDs, fine-mesh ten and reference-validation row defaults concern different tasks. None establishes a first-ten rule, stratification or random sampling for compensation.

The documented residual is true minus predicted displacement. The scalar potential was sampled at 720 angles on a 6 mm circle with 1 V normalization through order 12. The aggregate combines forbidden-order amplitudes and the sine terms at orders 4, 8 and 12 in quadrature. Archived manuscript values are means 267.5 → 21.3 µV, medians 273.5 → 18.7 µV, nominal 2.35 µV. The mean reduction is 92.04% and the residual-to-nominal ratio is 9.06 using rounded means. These summaries cannot recover the ten IDs or individual coefficients. Independent replay requires the original selector or case list and the field-analysis inputs.

## Environments and cost

| Evidence | Python | Gmsh | scikit-fem | scikit-learn | NumPy | SciPy |
|---|---|---|---|---|---|---|
| Historical main FEM generation | unknown | unknown | unknown | unknown | unknown | unknown |
| Historical saved MLP | unknown | — | — | 1.9.0 | unknown | unknown |
| Stage 1 | 3.12.10 | 4.15.2 | 12.0.2 | 1.9.0 | 2.5.2 | 1.18.0 |
| Stage 2 | 3.12.15 | 4.15.2 | 12.0.2 | 1.10.0 | 2.5.5 | 1.18.1 |
| Stage 3 | 3.12.15 | 4.15.2 | 12.0.2 | 1.10.0 | 2.5.5 | 1.18.1 |

The historical MLP contains the serialized _sklearn_version marker 1.9.0. That marker establishes the serialization version for this artifact only. Historical baseline versions are unconfirmed. See S1/environment/environment.json and pip_freeze.txt, and S2 and S3 configs/hardware_env.json and requirements_freeze.txt. Package installation records for validation environments cannot date the original simulations.

* Original hardware, worker count, per-case simulation and extraction times, inference timing and **total 51,974-row generation time are unknown**. V/inverse_model_merged_51974/metrics.csv records fits of 111.4764 s (MLP), 13.0034 s (RF) and 0.0280 s (Ridge). Forecasts in earlier reports are excluded.
* Stage 1 used Windows 10, 12 logical CPUs, approximately 16 GiB RAM, sequential fits, one BLAS thread and two RF jobs. The fresh MLP fit took 102.2717 s. The archived model took 0.0194387 s for one warmed batch of 10,395 inputs (1.870 µs per case amortized). These are S1/results/reproduction/fresh_mlp_comparison.json and metrics.csv timings. Single-request latency was not established.
* Stages 2–3 used Windows 11, Ryzen 5 7430U, six cores, twelve hardware threads, 15.425 GB reported RAM. Six worker processes handled the forward series and dual-mode campaign with single-thread numerical libraries. Finer meshes used fewer workers. Stage 3 RF used four jobs. Its ML database sums to 716.18 s across 142 fits.

| Validation cohort | Cases | Mean worker elapsed per case (s) | Minima processing included (s) | Linear solve only (s) |
|---|---:|---:|---:|---:|
| S2 Table 4 replay, 0.500 mm | 100 | 1.17444 | 0.45787 | 0.000616 |
| S2 forward, 0.500 mm | 1,000 | 1.20749 | 0.48411 | 0.000625 |
| S2 forward, 0.100 mm | 1,000 | 6.20655 | 1.62538 | 0.011164 |
| S3 dual mode, 0.100 mm | 5,000 | 10.97584 | 2.65697 + 2.82167 | 0.01722 + 0.02120 |

Means use t_total_s and component fields in S2 task JSON and the S3 CSV. Minima processing includes associated local analysis. The S3 pairs are in-phase then opposite-phase with factorization reuse. Elapsed worker durations overlap. The S3 session timer in progress.json records **9,285.86 s (2.58 h)** for 5,000 completions and no failures. The Running to 5000/5000 interval in reproducibility/campaign_timing.txt (first and last campaign records) is 9,161.218 s. The session timer wraps a wider code block in scripts/run_stage3_fem.py. The exact allocation of the difference is unknown. The summed task duration of 54,902.234 s is distinct from wall time. These timings concern the extension FEM campaign only.
