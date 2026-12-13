# PHYSSCR-159168 — Stage 1 scientific report

Prepared December 13, 2026.
Repository: https://github.com/snejokzboxik/ml-rf-trap. Branch: `revision/stage-01-statistical-validation`.

## 1. Executive summary

All submitted baseline results were independently reproduced on the recovered 41,579/10,395 seed-42 split. The saved MLP gives coordinate MAE **102.891015 µm**, RMSE **132.217767 µm**, and mean two-dimensional electrode-position error **163.537347 µm**. A fresh MLP fit also agrees: its maximum prediction difference from the saved estimator is 9.76e-13 µm. Ridge and Random Forest reconstructed from their original parameters reproduce the tracked metrics to numerical precision.

The original MLP advantage is supported by paired configuration bootstrap intervals. MLP MAE has a 95% interval [101.80, 103.99] µm; all nine paired differences (three metrics × three comparators) exclude zero in favor of MLP. These are conditional evaluation-sample intervals, not repeated-training uncertainty. After training-only model selection, **mlp** has the lowest measured evaluation MAE (102.891 µm); optimized model results and paired intervals are reported separately below.

For original noise-free models, Gaussian input noise σ=50 µm increases MLP MAE to **106.974 ± 0.097 µm** across 20 realizations, a **3.97%** increase. A common 50 µm coordinate bias gives **107.943–108.335 µm** across eight directions. These are synthetic measurement-coordinate perturbations, with unchanged physical truth; no experimental realism or stray-field simulation is claimed.

The evaluation set contains **0** configurations below 0.5 mm minimum separation, **6** at 0.5–1 mm, and **125** at 1–2 mm. Therefore behavior near the 0.15 mm acceptance threshold cannot be established. The original acceptance rate is unrecoverable from retained accepted records. An independent future acceptance-study protocol and 1000 fixed proposals have been prepared without running FEM. No Stage 2 physical validation is claimed.

## 2. Research objectives and scope


No dataset regeneration, large FEM calculation, forward-consistency campaign, mesh study, trajectories, compensation campaign, quadrupole observable generation, Jacobian/SVD or classical inverse-optimization study was performed.

## 3. Dataset and model verification


The exact dataset is `validation_results/generated_dataset_merged_51974/synthetic_clean_ml.csv` (SHA-256 `cb728c6d0453f184b360532d5eaeba620a6cefb9048ca6bd852182978ba435ce`). The submitted saved model is `validation_results/inverse_model_merged_51974/mlp.joblib` (SHA-256 `c914316ec094243cba6a796fb41f7f3352cf98691e5a2c9a8c5d8bed1a796a5e`). Historical FEM execution/mesh provenance cannot be independently reconstructed from the accepted CSV alone.

No explicit original train/evaluation index file or full `test_predictions.csv` survives. Applying the original sklearn `train_test_split(test_size=0.2, random_state=42)` to original row order recovers 41,579 training and 10,395 evaluation rows. The saved input and target scaler means match reconstructed training means exactly, and all reference metrics reproduce. The recovered membership, original sample IDs and row indices are saved in `results/reproduction/split_indices.csv`. The 300-row compact prediction export explicitly includes arbitrary source rows, so it was not used as an evaluation dataset.

The original model README/default CLI names an older `validation_results/generated_dataset/synthetic_clean.csv` path that is absent in this release. We therefore did not assume its path was authoritative: the retained merged 51,974-row CSV is linked by exact scaler statistics, reproduced split metrics and the compact export's source metadata. The compact export's approximately 100.51 µm MLP MAE has a different, mixed train/evaluation scope and is not the submitted held-out 102.89 µm result.


Dataset checks: 51,974 rows, 27 columns; no nonfinite model inputs/targets, duplicate feature rows, duplicate target rows or repeated sample IDs; all rows marked clean. Maximum absolute target is 499.997626 µm. Stored and independently recomputed separations agree exactly. All minima are in canonical angular order. Stored physical F columns match `F=-[W3,W1,W4,W2]` exactly. Four source-seed groups remain: {'20260723': 20000, '31415': 19979, '20260721': 9995, '20260725': 2000}. Source-seed counts are accepted counts, not attempted counts.

Important original utilities: `inverse_training.py` builds/splits/fits original regressors; `predict_inverse.py` defines inference sorting and electrode transformation; `synthetic_dataset.py`, `minima_modes.py`, `mesh.py`, `solver.py` and `real_scale.py` implement FEM generation; `merge_datasets.py` merges accepted rows; `learning_curve.py` preserves the separate historical learning-curve design; `docs/figures/generate_article_figures.py` creates original figures. No original utility was edited.

## 4. Experimental methodology

### Units and error definitions

Model inputs and native W targets are metres. Physical component analysis transforms predictions and truth to FEM order; aggregate scalar/vector metrics are invariant to this sign/permutation. Residuals are prediction minus truth. For N configurations, coordinate MAE is sum of absolute errors divided by 8N; RMSE is square root of total squared error divided by 8N. For each of 4N electrode pairs, the position error is the Euclidean norm of its two residual components. Position mean/median/p95/maximum pool those norms. `p95_absolute_coordinate_error_um` instead pools scalar absolute errors. Quantiles use NumPy's default linear interpolation. Residual standard deviations and between-realization SDs use ddof=1.

### Seeds, training and independence

[Frozen protocol](configs/protocol.json) records all seeds and requested cases. Seed 42 recovers the original outer split. Paired bootstrap uses seed 159168, 10,000 ordinary with-replacement samples of N complete configurations, and the same sampled indices for every model. RMSE is recalculated from resampled squared-error sums. Bootstrap intervals are marginal 2.5/97.5 percentiles; no multiplicity adjustment, p-value claim or claim about training uncertainty is made. Original reporting chose its best model on this historical evaluation set; conditional intervals do not correct that earlier selection. These data also do not substitute for external experimental validation.

For optimization, a common 80/20 fit/validation split **inside the original training partition** uses seed 159169: 33,263 fit rows and 8,316 selection-validation rows. Candidate scalers and models are fitted only to fit rows. All candidates are scored by coordinate MAE on identical validation rows. MLP retains its original internal 15% early-stopping holdout inside the fit portion; that holdout is not the common selection-validation set. Preprocessing is fitted on the MLP fit input before its internal early-stopping split, as in the original sklearn pipeline; neither outer evaluation rows nor common selection-validation rows enter scaler fitting. Selected settings are frozen before any optimized evaluation prediction and refitted on all 41,579 outer training inputs. No additional candidate was added based on evaluation results.

Learning curves use the original architecture and nominal training sizes 800, 4000, 8000, 16000, 23996 and 41579. Each seed 159180/159181/159182 independently permutes the training pool; subsets are nested within a seed. The same seed controls initialization and early-stopping split. Nominal size includes the 15% internal holdout (e.g. 35,342 actual optimization rows at nominal 41,579). The outer evaluation set remains fixed. Subset selection and initialization vary together; their variance contributions are not separately identifiable.

Gaussian perturbations use 20 seeds generated by `SeedSequence([159200, realization])`. Each of six coordinates receives independent N(0,σ²) noise. Identical standardized draws are scaled across σ and supplied identically to every model. Truth remains unchanged. All three measured minima are re-sorted using the original atan2 modulo 2π convention after noise/bias; no configuration is rejected after perturbation. Bias vectors have Euclidean magnitude b and angle 0°,45°,…,315° and are repeated for all three minima. Combined cases use (σ,b,θ)=(10,25,0°) and (25,25,45°), each with 20 realizations. Error bars across measurement realizations are SDs, not confidence intervals for evaluation sampling. No noise-trained model is used in primary tests.

### Models, losses and computational controls

Ridge minimizes standardized-target squared error plus α times squared coefficient norm; sklearn Ridge uses its default automatic solver (dense data: Cholesky). Random Forest uses squared-error impurity reduction, bootstrap trees and leaf-mean predictions on raw metre coordinates/targets. The MLP uses ReLU hidden layers, linear outputs, squared-error regression with L2 penalty, Adam, max_iter=3000, tolerance 1e-4, early-stopping validation R², validation_fraction=0.15 and n_iter_no_change=100. Original layers (128,64), α=1e-4, learning rate 1e-3 and batch 32 give **9672 trainable parameters**, independently counted from saved weight/bias arrays. Squared-error fitting and validation-MAE candidate selection serve different roles and are explicitly distinguished.

Framework: scikit-learn 1.9.0, Python 3.12.10, NumPy 2.5.2, SciPy 1.18.0, pandas 3.0.5, Matplotlib 3.11.2, joblib 1.5.3; full environment and pip freeze are retained. Models fit sequentially, BLAS is capped to one thread and forests to two workers, on 12 logical CPUs and approximately 16 GiB physical memory. Per-fit timings exclude serialization; overall elapsed and perturbation case timings include I/O where recorded. Inference timing is one warmed full-evaluation batch, not a single-call latency benchmark; timings are hardware/load dependent.

## 5. Experiment A — Reproduction

| model         |   coordinate_mae_um |   coordinate_rmse_um |   max_coordinate_error_um |   mean_position_error_um |   median_position_error_um |   p95_position_error_um |   max_position_error_um |
|:--------------|--------------------:|---------------------:|--------------------------:|-------------------------:|---------------------------:|------------------------:|------------------------:|
| ridge         |          170.616817 |           209.663012 |                985.042242 |               264.115242 |                 250.918665 |              504.384814 |             1083.688821 |
| random_forest |          129.513125 |           160.499889 |                638.749610 |               202.861061 |                 191.499168 |              387.938365 |              684.027777 |
| mlp           |          102.891015 |           132.217767 |                530.827204 |               163.537347 |                 150.774995 |              332.863771 |              564.401813 |
| training_mean |          250.174438 |           288.807303 |                502.632353 |               382.582665 |                 399.029010 |              599.796457 |              704.932291 |

All quantities in the table are µm. [Configuration predictions/truth/residuals](results/reproduction/) and [full-precision discrepancy table](results/reproduction/discrepancies.csv) permit independent recalculation. The original MLP artifact reproduces 102.8910149204/132.2177665079/163.5373468107 µm; the rounded manuscript values 102.89/132.22/163.54 agree. The reconstructed Ridge and Random Forest agree with original tracked metric values. The fresh MLP trained for 155 epochs in 102.27 s, with maximum saved-model prediction discrepancy 9.76e-13 µm, consistent with floating-point roundoff. Thus no replacement of published baseline numbers is warranted.

## 6. Experiment B — Confidence intervals and paired comparisons

| model         | metric                 |   estimate |   ci_low |   ci_high |
|:--------------|:-----------------------|-----------:|---------:|----------:|
| ridge         | coordinate_mae_um      |    170.617 |  169.647 |   171.572 |
| ridge         | coordinate_rmse_um     |    209.663 |  208.581 |   210.747 |
| ridge         | mean_position_error_um |    264.115 |  262.637 |   265.586 |
| random_forest | coordinate_mae_um      |    129.513 |  128.528 |   130.491 |
| random_forest | coordinate_rmse_um     |    160.500 |  159.305 |   161.694 |
| random_forest | mean_position_error_um |    202.861 |  201.321 |   204.406 |
| mlp           | coordinate_mae_um      |    102.891 |  101.802 |   103.986 |
| mlp           | coordinate_rmse_um     |    132.218 |  130.903 |   133.518 |
| mlp           | mean_position_error_um |    163.537 |  161.824 |   165.262 |
| training_mean | coordinate_mae_um      |    250.174 |  249.204 |   251.142 |
| training_mean | coordinate_rmse_um     |    288.807 |  287.935 |   289.663 |
| training_mean | mean_position_error_um |    382.583 |  381.236 |   383.934 |

| model_b       | metric                 |   difference_a_minus_b |   ci_low |   ci_high |   absolute_reduction |   relative_reduction_percent | excludes_zero   |
|:--------------|:-----------------------|-----------------------:|---------:|----------:|---------------------:|-----------------------------:|:----------------|
| ridge         | coordinate_mae_um      |                -67.726 |  -68.807 |   -66.649 |               67.726 |                       39.695 | True            |
| ridge         | coordinate_rmse_um     |                -77.445 |  -78.653 |   -76.246 |               77.445 |                       36.938 | True            |
| ridge         | mean_position_error_um |               -100.578 | -102.157 |   -98.974 |              100.578 |                       38.081 | True            |
| random_forest | coordinate_mae_um      |                -26.622 |  -27.347 |   -25.902 |               26.622 |                       20.556 | True            |
| random_forest | coordinate_rmse_um     |                -28.282 |  -29.089 |   -27.498 |               28.282 |                       17.621 | True            |
| random_forest | mean_position_error_um |                -39.324 |  -40.420 |   -38.233 |               39.324 |                       19.385 | True            |
| training_mean | coordinate_mae_um      |               -147.283 | -148.707 |  -145.849 |              147.283 |                       58.872 | True            |
| training_mean | coordinate_rmse_um     |               -156.590 | -158.066 |  -155.135 |              156.590 |                       54.219 | True            |
| training_mean | mean_position_error_um |               -219.045 | -221.172 |  -216.902 |              219.045 |                       57.254 | True            |

Signed differences are MLP minus comparator, so negative intervals favor MLP; absolute reductions are comparator minus MLP. All error-valued columns are µm and relative reductions are percentages. Relative-reduction intervals are also in the complete comparison CSV. All intervals retain within-configuration dependence across eight coordinates/four electrodes.

![Figure 1. Original-model point estimates with 95% configuration bootstrap intervals. Panels use different centers but equal widths within each metric to resolve the intervals; read absolute x-axis values when comparing models.](figures/bootstrap_confidence_intervals.png)

Figure 1. Original-model point estimates with 95% configuration bootstrap intervals. Panels use different centers but equal widths within each metric to resolve the intervals; read absolute x-axis values when comparing models. [Vector PDF](figures/bootstrap_confidence_intervals.pdf); [plot data](figures/bootstrap_confidence_intervals.csv).

On the fixed 10,395-configuration evaluation partition, a paired bootstrap with 10,000 configuration-level resamples yielded an MLP coordinate MAE of 102.89 µm (95% CI 101.80–103.99 µm). The MAE reductions relative to Ridge and Random Forest were 67.73 µm (39.69%) and 26.62 µm (20.56%), respectively; both paired difference intervals excluded zero. These intervals quantify evaluation-sample uncertainty conditional on the fitted models and do not include uncertainty from repeated training.

## 7. Experiment C — Components and physical scale

| component   |   mae_um |   rmse_um |    r2 |   mean_signed_residual_um |   residual_sd_um |   median_absolute_error_um |   p95_absolute_error_um |
|:------------|---------:|----------:|------:|--------------------------:|-----------------:|---------------------------:|------------------------:|
| F1x         |  101.146 |   130.292 | 0.798 |                     3.277 |          130.257 |                     80.821 |                 265.290 |
| F1y         |  104.611 |   133.823 | 0.785 |                     1.994 |          133.814 |                     85.716 |                 272.466 |
| F2x         |  103.938 |   133.390 | 0.788 |                     6.333 |          133.246 |                     84.388 |                 271.440 |
| F2y         |  102.407 |   131.912 | 0.792 |                    -7.674 |          131.695 |                     80.777 |                 271.597 |
| F3x         |  104.076 |   133.177 | 0.786 |                    -5.514 |          133.069 |                     83.408 |                 267.857 |
| F3y         |  101.835 |   131.148 | 0.793 |                     7.690 |          130.929 |                     81.436 |                 269.832 |
| F4x         |  100.629 |   130.043 | 0.798 |                    -7.155 |          129.852 |                     79.306 |                 265.762 |
| F4y         |  104.485 |   133.891 | 0.784 |                    -6.186 |          133.755 |                     83.676 |                 271.002 |

All four models, including the mean baseline, appear in [component metrics](results/component_metrics/metrics.csv). MLP component MAE ranges 100.629–104.611 µm; R² ranges 0.7845–0.7979. The spread is small relative to the ~103 µm overall MAE. Largest mean signed residual magnitude is 7.690 µm; signed offsets are present but no single electrode dominates mean reconstruction error. Component-wise comparisons are descriptive and not multiplicity-adjusted equivalence tests.

| model   | electrode   |   coordinate_mae_um |   mean_position_error_um |
|:--------|:------------|--------------------:|-------------------------:|
| mlp     | F1          |             102.879 |                  163.472 |
| mlp     | F2          |             103.173 |                  164.061 |
| mlp     | F3          |             102.955 |                  163.567 |
| mlp     | F4          |             102.557 |                  163.050 |

Directional performance pools four x or four y errors per configuration; paired CIs still resample complete configurations (10,000 draws, seed 159321):

| model         | direction   |   coordinate_mae_um |   coordinate_rmse_um |
|:--------------|:------------|--------------------:|---------------------:|
| ridge         | x           |             170.770 |              209.862 |
| ridge         | y           |             170.464 |              209.464 |
| random_forest | x           |             128.950 |              159.694 |
| random_forest | y           |             130.077 |              161.302 |
| mlp           | x           |             102.447 |              131.735 |
| mlp           | y           |             103.335 |              132.699 |
| training_mean | x           |             250.494 |              289.123 |
| training_mean | y           |             249.855 |              288.491 |

| model   | metric             |   y_minus_x_um |   ci_low |   ci_high | excludes_zero   |   resamples |   seed |
|:--------|:-------------------|---------------:|---------:|----------:|:----------------|------------:|-------:|
| mlp     | coordinate_mae_um  |          0.887 |    0.648 |     1.129 | True            |       10000 | 159321 |
| mlp     | coordinate_rmse_um |          0.964 |    0.702 |     1.224 | True            |       10000 | 159321 |

MLP y-coordinate MAE exceeds x-coordinate MAE by 0.887 µm (95% paired CI 0.648–1.129 µm). This small difference is statistically detectable in the fitted evaluation but less than 1% of the overall MAE; no physical cause or universal directional limitation is inferred. These are marginal, unadjusted comparisons. The full four-model directional comparison table is retained in `results/component_metrics/directional_paired_comparisons.csv`.

![Figure 2. Component-wise R² for all regressors and baseline.](figures/component_r2.png)

Figure 2. Component-wise R² for all regressors and baseline. [Vector PDF](figures/component_r2.pdf); [plot data](figures/component_r2.csv).

![Figure 3. Signed residual distributions for the eight physical FEM MLP outputs.](figures/mlp_residual_histograms.png)

Figure 3. Signed residual distributions for the eight physical FEM MLP outputs. [Vector PDF](figures/mlp_residual_histograms.pdf); [plot data](figures/mlp_residual_histograms.csv).

![Figure 4. Per-component parity plots, all evaluation configurations, with identity lines.](figures/mlp_component_parity.png)

Figure 4. Per-component parity plots, all evaluation configurations, with identity lines. [Vector PDF](figures/mlp_component_parity.pdf); [plot data](figures/mlp_component_parity.csv).

Nominal uniform-coordinate SD is 1000/√12=288.675135 µm. Actual pooled accepted-data coordinate SD is 288.701311 µm averaged across the eight component-specific SDs; the separately calculated flattened pooled SD is 288.702814 µm. The distribution is conditioned on acceptance; it is not assumed to remain exactly independent uniform. Component-specific empirical SDs are in [the context table](results/component_metrics/displacement_context.csv).

| metric                 |   value_um | reference                     |   reference_um |   ratio |   percent |
|:-----------------------|-----------:|:------------------------------|---------------:|--------:|----------:|
| coordinate_mae_um      |    102.891 | r0                            |      11480.000 |   0.009 |     0.896 |
| coordinate_mae_um      |    102.891 | uniform_coordinate_sd         |        288.675 |   0.356 |    35.642 |
| coordinate_mae_um      |    102.891 | accepted_pooled_coordinate_sd |        288.703 |   0.356 |    35.639 |
| coordinate_rmse_um     |    132.218 | r0                            |      11480.000 |   0.012 |     1.152 |
| coordinate_rmse_um     |    132.218 | uniform_coordinate_sd         |        288.675 |   0.458 |    45.802 |
| coordinate_rmse_um     |    132.218 | accepted_pooled_coordinate_sd |        288.703 |   0.458 |    45.797 |
| mean_position_error_um |    163.537 | r0                            |      11480.000 |   0.014 |     1.425 |
| mean_position_error_um |    163.537 | uniform_coordinate_sd         |        288.675 |   0.567 |    56.651 |
| mean_position_error_um |    163.537 | accepted_pooled_coordinate_sd |        288.703 |   0.566 |    56.646 |

Thus coordinate MAE/RMSE are 0.896%/1.152% of r0=11.48 mm, whereas the mean 2D position error is 1.425% of r0. The coordinate MAE is 35.64% of the nominal coordinate SD. Position-error ratios to coordinate SD are explicitly cross-metric normalizations, not percentages of variance explained; a natural nominal 2D RMS displacement scale is √2×288.675=408.248 µm. Coordinate errors and 2D position errors must not be interchanged.

## 8. Experiment D — Training-only optimization and fair comparison

Seven Ridge α values, six predeclared forest settings and six MLP settings were evaluated. [Candidate settings](configs/search_candidates.json), [all validation scores](results/hyperparameter_search/validation_scores.csv) and [frozen selections](results/hyperparameter_search/selected_parameters.json) are retained. All 19 configuration-level selection-validation prediction/truth/residual sets are saved in `results/hyperparameter_search/validation_predictions/` in the research archive, allowing score verification without refitting candidate models. The forest search varies 100/300/500 trees, depth None/24/16, leaf size 1/2/5 and feature fractions 1/0.75. MLP settings vary original and alternative architectures, α, learning rate and batch size without a large exhaustive grid. Model families share the same outer training-only selection protocol; search budgets differ because Ridge is inexpensive, so this is a modest comparison rather than an exhaustive optimum claim.

| model         |   candidate |   validation_mae_um | parameters                                                                                                                                                                                |
|:--------------|------------:|--------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ridge         |           0 |             171.675 | {"regressor__regressor__alpha": 0.0001}                                                                                                                                                   |
| random_forest |           2 |             131.694 | {"n_estimators": 500, "max_depth": null, "min_samples_leaf": 1, "max_features": 1.0}                                                                                                      |
| mlp           |           0 |             103.354 | {"regressor__regressor__hidden_layer_sizes": [128, 64], "regressor__regressor__alpha": 0.0001, "regressor__regressor__learning_rate_init": 0.001, "regressor__regressor__batch_size": 32} |

| model         |   coordinate_mae_um |   coordinate_rmse_um |   mean_position_error_um |   max_coordinate_error_um |   fit_seconds |   inference_seconds |   trainable_parameters |
|:--------------|--------------------:|---------------------:|-------------------------:|--------------------------:|--------------:|--------------------:|-----------------------:|
| ridge         |             170.612 |              209.663 |                  264.111 |                   985.211 |         0.020 |               0.001 |                  —     |
| random_forest |             129.463 |              160.402 |                  202.780 |                   639.419 |        63.693 |               0.736 |                  —     |
| mlp           |             102.891 |              132.218 |                  163.537 |                   530.827 |        96.125 |               0.018 |               9672.000 |

`trainable_parameters` applies to MLP only; blank cells for Ridge/forest are not zero-parameter claims. Optimized MLP has 9672 parameters. Original warmed inference times were 0.001448 s (Ridge), 0.458642 s (forest), and 0.019439 s (saved MLP) for 10,395 rows. Original refit forest/Ridge/fresh-MLP fit seconds are separately stored in A. Reported submitted fit times are preserved rather than compared as identical-hardware benchmarks.

| model_b                 | metric                 |   difference_a_minus_b |   ci_low |   ci_high |   relative_reduction_percent | excludes_zero   |
|:------------------------|:-----------------------|-----------------------:|---------:|----------:|-----------------------------:|:----------------|
| optimized_ridge         | coordinate_mae_um      |                -67.721 |  -68.803 |   -66.645 |                       39.693 | True            |
| optimized_ridge         | coordinate_rmse_um     |                -77.445 |  -78.653 |   -76.246 |                       36.938 | True            |
| optimized_ridge         | mean_position_error_um |               -100.574 | -102.153 |   -98.970 |                       38.080 | True            |
| optimized_random_forest | coordinate_mae_um      |                -26.572 |  -27.292 |   -25.851 |                       20.525 | True            |
| optimized_random_forest | coordinate_rmse_um     |                -28.185 |  -28.987 |   -27.401 |                       17.571 | True            |
| optimized_random_forest | mean_position_error_um |                -39.243 |  -40.339 |   -38.145 |                       19.352 | True            |
| training_mean           | coordinate_mae_um      |               -147.283 | -148.707 |  -145.849 |                       58.872 | True            |
| training_mean           | coordinate_rmse_um     |               -156.590 | -158.066 |  -155.135 |                       54.219 | True            |
| training_mean           | mean_position_error_um |               -219.045 | -221.172 |  -216.902 |                       57.254 | True            |

![Figure 5. Original versus training-only selected model performance on the fixed evaluation set.](figures/original_optimized_comparison.png)

Figure 5. Original versus training-only selected model performance on the fixed evaluation set. [Vector PDF](figures/original_optimized_comparison.pdf); [plot data](figures/original_optimized_comparison.csv).

The best optimized family is **mlp**. The paired optimized intervals above test whether its observed ranking is supported conditional on the fitted models. They do not establish global optimality or eliminate model-training variance. Full historical evaluation reuse is acknowledged; new external data remain necessary for experimental generalization claims.

## 9. Experiment E — Main-dataset learning curves

|   training_size |   realizations |   coordinate_mae_um_mean |   coordinate_mae_um_sd |   coordinate_rmse_um_mean |   coordinate_rmse_um_sd |   max_coordinate_error_um_mean |   max_coordinate_error_um_sd |   fit_seconds_mean |   fit_seconds_sd |   max_coordinate_error_um_worst |
|----------------:|---------------:|-------------------------:|-----------------------:|--------------------------:|------------------------:|-------------------------------:|-----------------------------:|-------------------:|-----------------:|--------------------------------:|
|             800 |              3 |                  121.521 |                  0.478 |                   151.358 |                   0.956 |                        597.866 |                       65.993 |              1.992 |            0.184 |                         674.064 |
|            4000 |              3 |                  109.656 |                  0.816 |                   139.639 |                   1.043 |                        574.386 |                       71.644 |             12.956 |            1.669 |                         653.990 |
|            8000 |              3 |                  105.974 |                  0.225 |                   135.599 |                   0.112 |                        522.575 |                        6.048 |             24.411 |            1.759 |                         528.557 |
|           16000 |              3 |                  104.253 |                  0.115 |                   133.725 |                   0.201 |                        553.692 |                       30.467 |             47.330 |            2.607 |                         587.991 |
|           23996 |              3 |                  103.727 |                  0.218 |                   133.034 |                   0.372 |                        567.529 |                       62.495 |             85.877 |            5.600 |                         639.590 |
|           41579 |              3 |                  102.763 |                  0.137 |                   132.086 |                   0.140 |                        525.382 |                       16.699 |            124.192 |            7.619 |                         543.016 |

|   from_training |   to_training |   mae_reduction_um |   relative_mae_reduction_percent |
|----------------:|--------------:|-------------------:|---------------------------------:|
|             800 |          4000 |             11.865 |                            9.764 |
|            4000 |          8000 |              3.682 |                            3.358 |
|            8000 |         16000 |              1.722 |                            1.625 |
|           16000 |         23996 |              0.525 |                            0.504 |
|           23996 |         41579 |              0.964 |                            0.930 |

![Figure 6. Main-dataset learning curves: mean ± sample SD across three independent fits.](figures/learning_curves.png)

Figure 6. Main-dataset learning curves: mean ± sample SD across three independent fits. [Vector PDF](figures/learning_curves.pdf); [plot data](figures/learning_curves.csv).

![Figure 7. Historical 29,995-dataset learning curve preserved separately for comparison.](figures/learning_curve_original_comparison.png)

Figure 7. Historical 29,995-dataset learning curve preserved separately for comparison. [Vector PDF](figures/learning_curve_original_comparison.pdf); [plot data](figures/learning_curve_original_comparison.csv).

The largest-size result is 102.763 ± 0.137 µm MAE and 132.086 ± 0.140 µm RMSE. The measured 23,996→41,579 increment changes mean MAE by 0.964 µm (0.93% reduction). This finite curve can show diminishing returns and persistent nonzero errors, but does not identify a proven asymptotic floor. A plateau interpretation remains consistent with, rather than proof of, inverse non-uniqueness; optimization, architecture, finite sampling and FEM labels may also limit performance. Maximum coordinate errors are not monotonic in training size: average-error improvement is not a guarantee of monotonically improving tails. All 18 prediction sets, sampled indices, epoch counts, warning lists, timing records and per-realization maxima are retained. Historical learning results and their original test population were not overwritten or pooled with the new curve.

## 10. Experiment F — Gaussian measurement noise

|   sigma_um |   realizations |   coordinate_mae_um_mean |   coordinate_mae_um_sd |   coordinate_rmse_um_mean |   coordinate_rmse_um_sd |   mean_position_error_um_mean |   mean_component_r2_mean |   coordinate_mae_um_absolute_change_um |   coordinate_mae_um_degradation_percent_mean |
|-----------:|---------------:|-------------------------:|-----------------------:|--------------------------:|------------------------:|------------------------------:|-------------------------:|---------------------------------------:|---------------------------------------------:|
|          0 |              1 |                  102.891 |                  0.000 |                   132.218 |                   0.000 |                       163.537 |                    0.790 |                                  0.000 |                                        0.000 |
|          5 |             20 |                  102.933 |                  0.013 |                   132.261 |                   0.010 |                       163.599 |                    0.790 |                                  0.042 |                                        0.040 |
|         10 |             20 |                  103.058 |                  0.024 |                   132.394 |                   0.022 |                       163.781 |                    0.790 |                                  0.167 |                                        0.162 |
|         25 |             20 |                  103.943 |                  0.057 |                   133.356 |                   0.051 |                       165.072 |                    0.787 |                                  1.052 |                                        1.023 |
|         50 |             20 |                  106.974 |                  0.097 |                   136.738 |                   0.096 |                       169.557 |                    0.776 |                                  4.083 |                                        3.968 |

![Figure 8. Coordinate MAE versus Gaussian noise; bars are SD across realizations.](figures/noise_mae.png)

Figure 8. Coordinate MAE versus Gaussian noise; bars are SD across realizations. [Vector PDF](figures/noise_mae.pdf); [plot data](figures/noise_mae.csv).

![Figure 9. Coordinate RMSE versus Gaussian noise; bars are SD across realizations.](figures/noise_rmse.png)

Figure 9. Coordinate RMSE versus Gaussian noise; bars are SD across realizations. [Vector PDF](figures/noise_rmse.pdf); [plot data](figures/noise_rmse.csv).

![Figure 10. Mean component R² versus Gaussian noise for all models.](figures/noise_r2.png)

Figure 10. Mean component R² versus Gaussian noise for all models. [Vector PDF](figures/noise_r2.pdf); [plot data](figures/noise_r2.csv).

![Figure 11. Eight individual MLP component R² values under Gaussian noise.](figures/noise_mlp_component_r2.png)

Figure 11. Eight individual MLP component R² values under Gaussian noise. [Vector PDF](figures/noise_mlp_component_r2.pdf); [plot data](figures/noise_mlp_component_r2.csv).

The primary result is modest mean degradation over the investigated synthetic range; at σ=50 µm, MLP mean position error is 169.557 µm, scalar absolute-error p95 is 276.795 µm, and the worst coordinate error across all 20 realizations is 588.447 µm. Noise can alter canonical point order: the mean number reordered at σ=50 µm is 83.05 of 10,395 configurations per realization. Sorting is re-applied, not silently omitted. This does not establish an experimental tolerance specification or guarantee individual-configuration accuracy.

All models, maxima, p95, vector metrics, per-component R², absolute changes and relative degradation are retained in `results/noise_robustness/`. Across-realization spread measures variability of injected noise conditional on this finite evaluation set. It does not incorporate systematic imaging calibration, correlated localization errors, field-model error or experimental domain shift. The training-mean predictor is unchanged by input perturbations, as expected.

## 11. Experiment G — Systematic coordinate bias and combined uncertainty

|   bias_um |   mae_min_um |   mae_max_um |   rmse_min_um |   rmse_max_um |   mae_degradation_min_percent |   mae_degradation_max_percent |
|----------:|-------------:|-------------:|--------------:|--------------:|------------------------------:|------------------------------:|
|         5 |      102.937 |      102.960 |       132.260 |       132.297 |                         0.045 |                         0.067 |
|        10 |      103.084 |      103.139 |       132.420 |       132.497 |                         0.187 |                         0.241 |
|        25 |      104.172 |      104.326 |       133.584 |       133.806 |                         1.245 |                         1.394 |
|        50 |      107.943 |      108.335 |       137.753 |       138.229 |                         4.910 |                         5.291 |

![Figure 12. Bias sensitivity for all three original regressors across eight directions.](figures/bias_direction_sensitivity.png)

Figure 12. Bias sensitivity for all three original regressors across eight directions. [Vector PDF](figures/bias_direction_sensitivity.pdf); [plot data](figures/bias_direction_sensitivity.csv).

![Figure 13. MLP MAE degradation versus bias magnitude and direction.](figures/mlp_bias_degradation.png)

Figure 13. MLP MAE degradation versus bias magnitude and direction. [Vector PDF](figures/mlp_bias_degradation.pdf); [plot data](figures/mlp_bias_degradation.csv).

For b=50 µm, MLP MAE spans 107.943–108.335 µm (4.91–5.29% above baseline), compared with 106.974 µm for independent Gaussian σ=50 µm. Bias magnitude is a fixed 2D norm; σ is a per-coordinate Gaussian SD, so their numerical equality does not imply identical perturbation energy. No uncertainty bars are assigned to a deterministic single-bias test; the eight directions are scenarios, not random replicates.

|   sigma_um |   bias_um |   angle_deg |   realizations |   coordinate_mae_um_mean |   coordinate_mae_um_sd |   coordinate_rmse_um_mean |   mean_position_error_um_mean |   coordinate_mae_um_degradation_percent_mean |
|-----------:|----------:|------------:|---------------:|-------------------------:|-----------------------:|--------------------------:|------------------------------:|---------------------------------------------:|
|         10 |        25 |           0 |             20 |                  104.438 |                  0.023 |                   133.894 |                       165.797 |                                        1.503 |
|         25 |        25 |          45 |             20 |                  105.243 |                  0.057 |                   134.765 |                       167.020 |                                        2.286 |

![Figure 14. Selected Gaussian-plus-bias cases; mean ± sample SD over 20 realizations.](figures/combined_noise_bias.png)

Figure 14. Selected Gaussian-plus-bias cases; mean ± sample SD over 20 realizations. [Vector PDF](figures/combined_noise_bias.pdf); [plot data](figures/combined_noise_bias.csv).

These experiments translate the measurement coordinate system while keeping electrode truth fixed. They do not simulate stray electric fields, thermal deformation or a translated physical trap. The necessary noisy/bias MLP prediction exports for later FEM consistency checks are in `results/noise_robustness/fem_handoff/`; no recalculated minima or physical validation metric is reported.

## 12. Experiment H — Applicability and minimum separation

| interval_mm   |   n_configurations |   fraction |   coordinate_mae_um |   coordinate_rmse_um |   mean_position_error_um |   median_position_error_um |   p95_position_error_um |
|:--------------|-------------------:|-----------:|--------------------:|---------------------:|-------------------------:|---------------------------:|------------------------:|
| 0.15-0.25     |                  0 |      0.000 |               —     |                —     |                    —     |                      —     |                   —     |
| 0.25-0.5      |                  0 |      0.000 |               —     |                —     |                    —     |                      —     |                   —     |
| 0.5-1         |                  6 |      0.001 |             108.466 |              129.663 |                  170.087 |                    148.617 |                 307.991 |
| 1-2           |                125 |      0.012 |             112.835 |              141.280 |                  179.048 |                    171.149 |                 342.546 |
| 2-4           |               1825 |      0.176 |             110.791 |              139.904 |                  174.794 |                    163.342 |                 346.555 |
| 4-6           |               4982 |      0.479 |             107.031 |              136.919 |                  169.747 |                    157.081 |                 342.140 |
| 6-inf         |               3457 |      0.333 |              92.385 |              120.272 |                  148.073 |                    135.863 |                 303.402 |

![Figure 15. Coordinate errors by separation interval; 95% configuration bootstrap intervals when n≥30.](figures/separation_errors.png)

Figure 15. Coordinate errors by separation interval; 95% configuration bootstrap intervals when n≥30. [Vector PDF](figures/separation_errors.pdf); [plot data](figures/separation_errors.csv).

![Figure 16. Evaluation support in each requested separation interval.](figures/separation_counts.png)

Figure 16. Evaluation support in each requested separation interval. [Vector PDF](figures/separation_counts.pdf); [plot data](figures/separation_counts.csv).

![Figure 17. Configuration-MAE distributions by separation interval.](figures/separation_error_distributions.png)

Figure 17. Configuration-MAE distributions by separation interval. [Vector PDF](figures/separation_error_distributions.pdf); [plot data](figures/separation_error_distributions.csv).

Requested intervals are preserved, including empty bins. Confidence intervals are not reported for the six configurations in 0.5–1 mm; 1–2 mm and larger bins receive 10,000-resample intervals with seeds 159300+bin index. A separately labeled 0.15–2 mm pooled sparse-tail table (131 configurations) uses seed 159310 and does not replace the requested bins. Full-data minimum separation is 0.305422 mm; the evaluation subset minimum is 0.643808 mm. No observations near 0.15 mm support threshold-neighborhood claims.

| model         |   spearman_r |   p_value |
|:--------------|-------------:|----------:|
| ridge         |        0.053 |     0.000 |
| random_forest |       -0.233 |     0.000 |
| mlp           |       -0.135 |     0.000 |
| training_mean |        0.178 |     0.000 |

MLP error tends to be lower at wider separation (Spearman ρ=-0.1354), but interval means are not strictly monotonic and separation may covary with geometry. The large sample makes small correlations statistically detectable; p-values are descriptive and do not imply a physical causal mechanism. The >6 mm MLP bin gives 92.385 µm MAE, versus 110.791 µm at 2–4 mm. Results apply only to the accepted three-minimum population and never extrapolate to rejected, nominal single-minimum or unresolved configurations.

## 13. Experiment I — Acceptance-rate audit

Only **51,974 accepted configurations** are recoverable. Total attempts, successful FEM solves, rejected configurations, fewer/more-than-three minima, separation rejections and solver failures are **unknown**, not zero. No acceptance percentage is calculated. Contiguous merged sample IDs were assigned after acceptance and cannot supply a denominator. The 3,943 accepted rows containing 4,840 rejected local-minimum candidates describe candidate detection within accepted solves, not rejected electrode configurations.

Original generation utilities support rejected CSVs, progress and summary files, but those historical files are not in the retained repository/history or supplied manuscript archive. `merge_datasets.py` summarizes the merged accepted view using clean row counts and zero solver failures; those summaries do not recover original proposal statistics. Full audit and evidence references are in `results/acceptance_audit/audit.json`.

A bounded replay of the original uniform PRNG (first 50,000 draws per recorded source seed; no FEM) matches all eight coordinates of every accepted record exactly. Partial source indices can therefore be recovered:

|     seed |   accepted_rows_retained |   exact_eight_coordinate_matches |   maximum_matched_index |   unrepresented_prefix_indices |
|---------:|-------------------------:|---------------------------------:|------------------------:|-------------------------------:|
| 20260721 |                     9995 |                             9995 |                   10000 |                              5 |
| 20260723 |                    20000 |                            20000 |                   20000 |                              0 |
| 20260725 |                     2000 |                             2000 |                    2000 |                              0 |
|    31415 |                    19979 |                            19979 |                   20000 |                             21 |

Five draws inside the matched 1–10,000 prefix of seed 20260721 and 21 inside the 1–20,000 prefix of seed 31415 are unrepresented. They cannot be assigned rejection reasons or used to infer total attempts: end-of-run metadata and merge inclusion decisions are absent, trailing proposals may be unknown, and unrepresented inputs may be rejected or unretained. No denominator or acceptance rate is inferred from these partial indices. This strengthens provenance matching without converting missing outcomes into fabricated failures. Full mapping is in `results/acceptance_audit/prng_matched_source_indices.csv`.

`scripts/acceptance_study.py --prepare-only` has saved 1000 independently seeded, fixed uniform proposals (seed 159400) and the current complete numerical configuration. No FEM was launched. Future study design: one solve per proposal, no replacement of rejects, single worker, persistent per-attempt inputs/output/diagnostics/exceptions, exact minima counts, separate fewer/more-than-three categories, separation rejection, and binomial Wilson CI at completion. The dedicated `acceptance_worker.py` records geometry, mesh, Laplace-solve, field-recovery and minimum-detection phases and whether Laplace solving succeeded. Mocked control-flow tests verify phase classification without executing FEM. Worker crashes/timeouts with ambiguous failure stage are marked unresolved rather than falsely counted as numerical solver failures; Stage 2 must inspect these records before reporting the breakdown. This would estimate acceptance for the new fixed pipeline, not retrospectively recover the historical acceptance rate.

## 14. Optional angular-ordering investigation

|   lower_deg |   upper_deg |   n_configurations |   coordinate_mae_um |
|------------:|------------:|-------------------:|--------------------:|
|       0.000 |       0.500 |                139 |              99.945 |
|       0.500 |       1.000 |                120 |              98.195 |
|       1.000 |       2.000 |                230 |             101.181 |
|       2.000 |       5.000 |                710 |             103.978 |
|       5.000 |      10.000 |               1169 |             100.740 |
|      10.000 |      20.000 |               1926 |             101.714 |
|      20.000 |      45.000 |               3319 |             105.968 |
|      45.000 |     180.000 |               2782 |             101.153 |

![Figure 18. Clean-data error versus proximity of any minimum to the positive-x ordering discontinuity.](figures/angular_ordering_proximity.png)

Figure 18. Clean-data error versus proximity of any minimum to the positive-x ordering discontinuity. [Vector PDF](figures/angular_ordering_proximity.pdf); [plot data](figures/angular_ordering_proximity.csv).

The closest 0–0.5° group has 139 configurations and 99.945 µm MLP MAE. The observed clean-data strata do not show a monotonic error increase toward the ordering boundary. Measurement perturbations can still cause relabeling; absence of a clean-data trend is not proof of representation continuity.

The preliminary permutation-invariant alternative was not fitted. The completed angular diagnostic does not justify claiming sorting-induced clean-data degradation.

## 15. Unexpected and negative results

- Every baseline, including a fresh full MLP fit, reproduced to numerical precision; the missing original Ridge/forest files did not prevent deterministic recovery.
- Nominal threshold 0.15 mm is not matched by near-threshold evaluation coverage.
- Historical acceptance denominators cannot be recovered; neither accepted-only counts nor minimum-candidate rejections justify an estimated acceptance rate.
- Gaussian-noise degradation is modest in population averages but maxima remain hundreds of micrometres; statistical support does not imply precision control.
- Angular proximity alone does not establish a clean-data sorting failure. Any alternative-feature result is reported regardless of sign.
- Model selection and learning curves are finite, local experiments. No lower bound, global optimum, experimental realism or unique inverse is claimed.

## 16. Limitations and scientific interpretation

Six observed coordinates predict eight independently proposed displacement components within an accepted synthetic distribution. Statistical predictive correlation and a favorable bootstrap comparison do not establish a unique physical inverse. Numerical/FEM label uncertainty, experimental localization covariance and calibration biases, axial effects, electrode tilt, field mismatch, historical generation provenance and real-trap applicability remain outside this stage. Acceptance changes the proposal distribution; accuracy is conditional on that accepted population. Component residual offsets, tails, historical test reuse and finite search/retraining budgets must remain visible in the revised text.

The original observed MLP advantage is statistically supported for the stated conditional population. Optimized-family results and learning-realization spread provide additional evidence but do not resolve all training uncertainty. Noise/bias tests quantify sensitivity without assigning realistic experimental probabilities. New acceptance and physical forward-consistency calculations remain required for corresponding claims.

## 17. Computational costs, validation

| stage                |   fits |   fit_seconds |   warnings |
|:---------------------|-------:|--------------:|-----------:|
| original_refits      |      4 |       139.747 |          0 |
| selection_candidates |     19 |       671.729 |          0 |
| selected_refits      |      3 |       159.838 |          0 |
| learning_fits        |     18 |       890.275 |          0 |

Recorded summed fit time: 1861.589 s. Recorded perturbation-case elapsed time: 149.688 s. Elapsed since repository clone to execution-summary generation: 3896.203 s. These are distinct measures; summed work is not wall time because analysis and one training process overlapped. Forest checkpoint compression is substantial and is included in elapsed time but excluded from fit timing.

Numerical verification status: **passed**; 657 saved prediction metric sets independently recomputed, including all 153 perturbation cases × four models. Final combined test suite: **43 passed, 0 failed, 0 errors**; status **passed**.

## References and inspectable evidence

- Original code/data/model: pinned initial repository commit and `environment/original_file_manifest.csv`.
- [scikit-learn MLPRegressor documentation](https://scikit-learn.org/1.9/modules/generated/sklearn.neural_network.MLPRegressor.html) and installed estimator parameters/source: squared-error/Adam behavior and early-stopping R².
- [scikit-learn RandomForestRegressor documentation](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.RandomForestRegressor.html) and [Ridge documentation](https://scikit-learn.org/1.9/modules/generated/sklearn.linear_model.Ridge.html): regression objectives.
- All result tables are direct exports/copies of configuration-level numerical calculations. Seeds, parameters, versions, warnings, indices and source hashes are retained under `configs/`, `environment/` and the corresponding result folders.
