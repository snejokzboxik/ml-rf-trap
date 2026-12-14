# Stage 3 Statistical Validation Report (`PHYSSCR-159168`)

## 1. Bootstrap & Variance Separation Methodology

Paired statistical comparisons were computed using **`10,000` ordinary cluster-bootstrap resamples** (`seed = 159168`) over the `1,000` held-out test configurations (`run_statistical_analysis.py`), resampling entire configurations so within-configuration correlations across all 8 displacement outputs remain intact, with `RMSE = sqrt(mean(config_MSE))`. To avoid conflating evaluation-sample uncertainty with training stochasticity, we report:

1. **`seed42` paired bootstrap 95% CIs** (exact paired comparison for canonical seed `42`).
2. **`ens5_pred` paired bootstrap 95% CIs** (evaluated on the 5-seed ensemble-average prediction).
3. **`paired_seed_variability`** (mean ± SD across the 5 paired training initializations `[42, 159301..159304]`).

## 2. Paired Comparisons (`tables/paired_bootstrap_comparisons.csv`, `figures/fig03`)

Positive reductions indicate `Baseline minus Improved > 0`:

| Comparison (`Improved` vs `Baseline`) | Scope | MAE Reduction (µm) [95% CI] | Rel MAE Red (%) | RMSE Reduction (µm) [95% CI] | Pos Err Reduction (µm) [95% CI] | Excludes 0? |
|---|---|---:|---:|---:|---:|---|
| **`MLP-8` vs `MLP-6`** | `seed42` | `+1.462` `[-0.441, +3.340]` | `+1.34%` | `+1.041` `[-1.016, +3.129]` | `+2.492` `[-0.416, +5.360]` | `False` |
| `MLP-8` vs `MLP-6` | `ens5_pred` | `+1.477` `[+0.329, +2.634]` | `+1.39%` | `+1.405` `[+0.185, +2.617]` | `+2.034` `[+0.325, +3.777]` | `True` |
| **`MLP-10` vs `MLP-8`** | `seed42` | **`+37.251`** `[+33.400, +41.151]` | **`+34.47%`** | **`+48.250`** `[+43.368, +53.132]` | **`+68.565`** `[+62.632, +74.552]` | **`True`** |
| `MLP-10` vs `MLP-8` | `ens5_pred` | **`+40.490`** `[+36.923, +43.995]` | **`+38.74%`** | **`+52.287`** `[+47.831, +56.773]` | **`+74.453`** `[+68.948, +79.918]` | **`True`** |
| **`MLP-10` vs `MLP-6`** | `seed42` | **`+38.714`** `[+34.774, +42.636]` | **`+35.34%`** | **`+49.291`** `[+44.392, +54.167]` | **`+71.057`** `[+65.090, +77.039]` | **`True`** |
| `MLP-10` vs `MLP-6` | `ens5_pred` | **`+41.966`** `[+38.347, +45.578]` | **`+39.59%`** | **`+53.693`** `[+49.177, +58.302]` | **`+76.486`** `[+70.850, +82.078]` | **`True`** |
| `MLP-16` vs `MLP-10` | `seed42` | `+0.682` `[-1.661, +3.066]` | `+0.96%` | `+0.259` `[-2.393, +2.917]` | `+0.493` `[-2.783, +3.834]` | `False` |
| `MLP-16` vs `MLP-10` | `ens5_pred` | `-1.337` `[-2.603, -0.059]` | `-2.09%` | `-1.965` `[-3.349, -0.598]` | `-1.902` `[-3.676, -0.100]` | `True` (worse) |
| `MLP-16-log` vs `MLP-16` | `seed42` | `-0.800` `[-2.551, +0.934]` | `-1.14%` | `-1.253` `[-3.156, +0.645]` | `-1.208` `[-3.672, +1.234]` | `False` |
| `MLP-6-hist-500` vs `MLP-6` | `seed42` | `-0.039` `[-1.454, +1.329]` | `-0.04%` | `-1.020` `[-2.542, +0.449]` | `-0.627` `[-2.772, +1.466]` | `False` |
| `MLP-6-orig-full` vs `MLP-6` | `seed42` | `+7.144` `[+5.374, +8.871]` | `+6.52%` | `+6.720` `[+4.728, +8.686]` | `+9.899` `[+7.114, +12.608]` | `True` |
| `Ridge-8` vs `Ridge-6` | `seed42` | `+31.164` `[+28.949, +33.381]` | `+18.25%` | `+36.775` `[+34.638, +38.944]` | `+45.880` `[+42.812, +48.957]` | `True` |
| `RF-8` vs `RF-6` | `seed42` | `+15.341` `[+13.338, +17.362]` | `+10.27%` | `+18.988` `[+16.612, +21.338]` | `+23.991` `[+20.890, +27.106]` | `True` |
| `MLP-opt-8` vs `MLP-opt-6` | `seed42` | `+0.603` `[-1.153, +2.346]` | `+0.56%` | `+0.732` `[-1.246, +2.693]` | `+0.648` `[-2.024, +3.317]` | `False` |

### Repeated-Training Variability (`5` Paired Seeds)

- **`MLP-8` vs `MLP-6`**: `5/5` seeds slightly better, mean MAE reduction **`+1.478 ± 0.919 µm`** (range `+0.304` to `+2.672 µm`).
- **`MLP-10` vs `MLP-8`**: `5/5` seeds dramatically better, mean MAE reduction **`+38.477 ± 1.221 µm`** (range `+37.251` to `+39.832 µm`), RMSE reduction `49.725 ± 2.045 µm`.
- **`MLP-16` vs `MLP-10`**: mean MAE difference **`-1.157 ± 1.263 µm`** (adding flat-well in-phase curvatures degrades 4 of 5 seeds slightly).
- **`MLP-6` vs `MLP-6-hist-500`**: `-0.187 µm` (`5`-seed averages `109.74` vs `109.55 µm`) — mesh resolution (`0.500` vs `0.100 mm`) introduces zero measurable accuracy bias.

## 3. Component-Wise & Separation-Stratified Results

Across all `8` physical F-order electrode components (`MLP-10_mean5`, `tables/component_r2_summary.csv`), MAE drops uniformly to **`69.09–70.30 µm`** and component `R²` rises uniformly from `0.759–0.779` (`MLP-6`) and `0.767–0.780` (`MLP-8`) to **`0.9034–0.9098`**. Across separation strata (`tables/separation_stratified_errors.csv`), `MLP-10` improves MAE across every stratum, including `<1.50 mm` (`117.4 -> 70.9 µm`, `R²: 0.671 -> 0.887`, `n=9`) and `>=5.50 mm` (`102.2 -> 62.2 µm`, `R²: 0.805 -> 0.931`, `n=477`).

## 4. Effect-Size Interpretation

Distinguishing statistical significance from practical utility: while `(x_opp, y_opp)` alone (`MLP-8`) reaches nominal significance in 5-seed ensemble averaging (`+1.48 µm`), its practical effect on coordinate MAE (`~1.3%`) is negligible and vanishes under `σ >= 25 µm` coordinate noise. By contrast, adding `(opp_min_eig1, opp_min_eig2)` (`MLP-10`) delivers a **large physical effect size** (`~38.5–40.0 µm` single-model / `~42.0 µm` ensemble MAE reduction; `~71–76 µm` reduction in 2D electrode-position error), roughly **35%–40%** lower error with non-overlapping CIs.
