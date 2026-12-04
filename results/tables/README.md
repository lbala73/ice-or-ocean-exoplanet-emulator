# Table guide

Every number in the figures comes from these files. Each is written by one script; rerun that script
rather than editing a file.

## Conventions

**Common columns**

| Column | Meaning |
|---|---|
| `subset` | benchmark subset: `multi-partial`, `multi-complete` or `single-complete` |
| `method` | released method (folder name upstream); `train_mean` is the no-skill reference |
| `gcm` | climate model of the simulations (`um`, `exocam`), or `all` for both pooled |
| `simulation_id`, `planet_id` | benchmark identifiers; one planet can be simulated by both GCMs |
| `n_simulations`, `n_planets` | rows used, and unique planets among them |

**Suffixes**

| Suffix | Meaning |
|---|---|
| `_lo`, `_hi` (or `lo`, `hi`) | 95 % interval (bootstrap over `planet_id` unless a column says otherwise) |
| `_true`, `_emu` | climate model, emulator |
| `_error`, `_abs_error` | emulator minus GCM, and its absolute value |
| `_sea`, `_fresh` | freezing point 271.35 K (primary) or 273.15 K (sensitivity) |

An empty cell means the value was not computed: the fluxes are missing for that simulation, or there
are too few planets for an interval.

**Quantities and units**

| Name | Meaning | Unit |
|---|---|---|
| `Ts` | surface temperature | K |
| `S0` | stellar flux at the planet | W m⁻² |
| `bias_global`, `bias_dayside`, `bias_nightside` | area-weighted emulator minus GCM `Ts` | K |
| `f_open` | share of surface warmer than the freezing point (a proxy; no sea ice in the data) | fraction 0–1 |
| `delta_f_open` | emulator minus GCM `f_open` | fraction |
| `false_ocean`, `false_ice` | area wrongly unfrozen, wrongly frozen | fraction |
| `regime` | Snowball, Eyeball or Ice-Free, from `f_open` | |
| `asr`, `olr` | absorbed starlight, emitted heat | W m⁻² |
| `toa` | top-of-atmosphere imbalance, mean ASR minus mean OLR | W m⁻² |
| `albedo` | Bond albedo | none |
| `greenhouse` | 1 − OLR / (σ⟨Ts⁴⟩) | none |
| `neg_asr_area`, `neg_olr_area` | share of surface with (unphysical) negative values | fraction |
| `neg_asr_flux` | area mean of the negative part, as a positive number | W m⁻² |
| `min_asr` | lowest grid-cell ASR | W m⁻² |

## True climate models (scripts 02, 02b)

| File | One row per | Notes |
|---|---|---|
| `truth_per_simulation.csv` | test simulation | `Ts_mean_K`, `f_open_proxy`, `regime`, mean fluxes, imbalance. Multi subsets only. |
| `truth_toa_imbalance.csv` | subset, GCM | spread of the GCMs' own imbalance: `mean_Wm2`, `median_Wm2`, `mean_abs_Wm2`, `p95_abs_Wm2`, `max_abs_Wm2` |
| `gate_a_counts.csv` | subset, regime | `n_um`, `n_exocam`; `n_all` / `n_any` = planets in the regime in all / at least one of their runs |
| `gate_a_decision.csv` | subset | which reporting tier applies; whether per-GCM Snowball rates are allowed; shared pairs |
| `gate_a_disagreements.csv` | planet | shared planets that UM and ExoCAM place in different regimes |
| `d1_bin_counts.csv` | subset, variable, bin | true test cases per bin, counted before any emulator result |

## Emulator audit (script 03)

| File | One row per | Notes |
|---|---|---|
| `gate_b.csv` | method, variable | `released` and `recomputed` RMSE; `passed` |
| `methods_audited.csv` | subset, method folder | whether a prediction file was found (`audited`), which one, and whether samples exist |
| `audit_per_simulation.csv` | subset, method, simulation | every D1–D3 value; the source for most summaries. `Ts_true` is the true global mean |
| `d1_ts_bias.csv` | subset, method, GCM, bin | `binned_by` = `overall`, `Ts_true` or `S0`; `descriptive_only` = fewer than 10 planets. `bias_global_abs` is the mean absolute bias |
| `d2_f_open.csv` | subset, method, GCM | mean `delta_f_open`, `false_ocean`, `false_ice`, mean absolute change |
| `d2_confusion.csv` | subset, method, GCM, regime pair | `count` of simulations |
| `d2_regime_rates.csv` | subset, method, GCM, true regime | `status` = `reportable`, `exploratory` or `counts only`; `rate`; `interval` names the interval type |
| `d3_consistency.csv` | subset, method, GCM | means of imbalance, errors and negative-flux measures; worst cases |
| `d3_t21_reference.csv` | subset | negative ASR produced by spectrally smoothing the **true** maps (T21) |
| `mean_vs_samples_per_sim.csv` | probabilistic method, simulation | `f_open` and greenhouse from the mean map and averaged over samples; `p_<regime>` = share of samples |
| `mean_vs_samples.csv` | subset, method, GCM | summary of those differences |

## Inter-GCM yardstick (script 04)

| File | One row per | Notes |
|---|---|---|
| `d4_rmse_check.csv` | subset, method, variable | released against recomputed RMSE on the shared-planet files |
| `d4_per_pair.csv` | planet pair, quantity | `true_um`, `true_exocam`, `emu_um`, `emu_exocam`, errors, `abs_disagreement`. `Ts_*_K` in K, `toa_Wm2` in W m⁻² |
| `d4_yardstick.csv` | subset, method, prediction, quantity | `mean_ratio` = `mean_error` / `mean_disagreement` (primary); `median_ratio` likewise. Below 1: the error is smaller than the disagreement |

In both, `prediction` = `point` (mean prediction) or `samples` (averaged over the ensemble).
`*_n_boot_valid` counts usable bootstrap repeats.

## Sensitivity and comparisons (script 05)

`verdict` is `holds` (interval on the same side of the reference in every threshold setting),
`not robust` (in some only), `not found` (never; this is not proof of no difference),
`descriptive only` or `too few planets`.

| File | One row per | Notes |
|---|---|---|
| `gate_c_regime_counts.csv` | method, definition, regime | `tf`, `cutoff_percent`; `n_true`, `n_correct`, `n_predicted` |
| `gate_c_f_open_bias.csv` | method, GCM, quantity | values at both freezing points (`sea`, `fresh`) |
| `gate_c_d4_f_open.csv` | method, statistic | open-ocean yardstick ratios at both freezing points; reference is 1 |
| `gate_c_mean_vs_samples.csv` | probabilistic method | absolute error of the mean map minus that of the sample average (below 0: mean map closer) |
| `paired_comparisons.csv` | quantity, method pair, setting | `difference` = `method_a` − `method_b`; `better` is named only when the verdict holds |

## Extra figure data (script 07)

| File | One row per | Notes |
|---|---|---|
| `map_mean_error.csv` | grid cell, method | `lat`, `lon` in degrees (`lon` 0 faces the star); `mean_error_K`; share of simulations with false ocean or ice |
| `longitude_profile.csv` | longitude, method | latitude-weighted mean `error_K` |
| `example_maps.csv` | grid cell, source | `Ts_K` for one planet per regime; `source` = `truth` or a method |
| `ensemble_coverage.csv` | method, quantity, level | `nominal` level, `expected` coverage of a perfect ensemble of `n_samples`, observed `coverage` (all fractions) |
| `released_rmse.csv` | subset, method | released seed-0 surface-temperature RMSE |
| `day_night_contrast.csv` | method, GCM | `night_minus_day_K`: nightside minus dayside bias per simulation, averaged |
