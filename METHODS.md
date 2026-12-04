# Methods

How the audit is defined and what was decided when. Installation and run instructions are in [`README.md`](README.md); column definitions are in [`results/tables/README.md`](results/tables/README.md).

## Goal
Audit the physical and habitability-relevant fidelity of the released machine-learning baselines from the ThousandWorlds benchmark (Stevenson et al., 2026, arXiv:2606.18338). This is a diagnostic audit of released predictions; no model is trained.

## Analysis rules
1. **Inspect before analysing:** dataset keys, array shapes, units and missing-value masks are taken from the output of `scripts/01_inspect_data.py`, not assumed.
2. **Upstream assets are used verbatim:** ThousandWorlds' latitude weights, test splits and evaluation masks are imported, not re-implemented.
3. **Fluxes are not rescaled:** ASR and OLR in the dataset and released predictions are in W m^-2. Upstream divides them by `F_star` (full `S0`, not `S0 / 4`) only inside model preprocessing, so loaded values are never multiplied by `S0`.
4. **There is no sea-ice variable:** the 2D outputs are only `Ts`, `ASR` and `OLR`. Open-ocean fraction (`f_open`) is strictly a surface-temperature threshold proxy.
5. **Mathematics is tested on synthetic planets:** diagnostics live in `src/metrics.py` and are checked in `tests/test_metrics.py` against planets with known answers.
6. **Numbers come from files:** reported metrics are written to `results/tables/*.csv` by a script, and figures read from those CSVs.

## What was decided when
This was not a formal pre-registration. The commit history records the order.
- **Written before the data were opened (first commit):** the aims of D1-D4, the open-ocean thresholds and regime cutoffs, and the idea of Gates A-C.
- **Refined after inspecting files and shapes, before any diagnostic was computed:** the flux units, the three-tier Gate A rule, the Gate B reference (released seed-0 values instead of the paper's 5-seed means), the scope of Gate C (D2 only), the planet-clustered bootstrap, the ratio-of-aggregates form of D4 and the comparison of mean predictions with samples. The inspection had already shown that some emulators predict negative ASR.
- **Added after the true-GCM audit, before any emulator diagnostic:** per-GCM reporting, the median-based D4 ratio and the D1 bins.
- **Added after seeing emulator results, so treat as exploratory:** the T21 smoothing reference for negative ASR, the ensemble calibration check and the day-night bias contrast.

## Core Diagnostics (All Using Upstream Latitude Weights `w`)
- **D1 — Conditional Ts bias:** Area-weighted `(Ts_emu - Ts_GCM)` globally and on the dayside (substellar) hemisphere, binned by true global-mean `Ts` and instellation `S0`.
  - Bins, fixed from true data before any emulator result (`results/tables/d1_bin_counts.csv`): `Ts` `<220`, `220-250`, `250-280`, `>=280 K`; `S0` `500-800`, `800-1100`, `1100-1500 W m^-2`. A value on an edge goes in the upper bin (1500 stays in the top `S0` bin).
  - A bin, or a per-GCM part of one, with `< 10` unique planets is descriptive only: report count and mean bias, draw no conclusion.
  - Day-night contrast (added after the first D1 results): to say the bias is larger at night, bootstrap nightside minus dayside bias per simulation (`results/tables/day_night_contrast.csv`), pooled and per GCM. An interval on the nightside bias alone does not test this.
- **D2 — Open-ocean fraction & regimes:** `f_open = sum_lat((w / sum(w)) * mean_lon(Ts > Tf))`. Report continuous `Delta f_open` first, then 3x3 regime confusion matrices (Snowball `<1%`, Eyeball `1–99%`, Ice-Free `>99%`) reporting both false ocean and false ice. Primary `Tf = 271.35 K` (seawater), sensitivity `273.15 K` (freshwater) and `5%/95%` cutoffs.
- **D3 — Cross-variable consistency:** From fluxes in W m^-2, compute TOA imbalance (`<ASR> - <OLR>`, in W m^-2), plus two dimensionless quantities: Bond albedo (`1 - <ASR> / (S0/4)`) and greenhouse parameter (`1 - <OLR> / (sigma * <Ts^4>)`, `sigma = scipy.constants.Stefan_Boltzmann`), comparing emulators to true GCMs.
- **D4 — Inter-GCM yardstick:** On `shared_planets` (64 entries = 32 UM/ExoCAM pairs in `multi-partial`; 62 = 31 pairs in `multi-complete`), compute the ratio of emulator error to UM-vs-ExoCAM disagreement for D1–D3. Form the ratio of aggregates over pairs (e.g. `MAE_emu / MAE_UM-ExoCAM`), never a mean of per-pair ratios, since a pair's disagreement can be zero. Always report numerator and denominator too. The mean-based (`MAE`) ratio is primary; also report the median-based ratio (median absolute error / median absolute disagreement) and the per-pair values, because single pairs can differ greatly (e.g. `planet_id` 24). This differs from upstream `relative_rmse`, which averages per-pair ratios.
- **Ensemble calibration (secondary check, added after the D1–D4 results):** for `GPLFR` and `PPCA-ICM`, the share of test simulations whose true value lies inside the central 50/80/90 % interval of the 64 samples (`inside_central_interval`), for global, dayside and nightside mean `Ts` and `f_open` (271.35 K), with a bootstrap over `planet_id`. Compare with `expected_interval_coverage`, not the nominal level: a perfectly calibrated 64-sample ensemble is expected to give about 48.5/77.5/87.2 %. Interval ends count as inside; tied values (`f_open` of 0 or 1) make the reference approximate there. Coverage alone does not separate bias from too little spread.
- **GCM confounding:** in the test sets, true Snowballs are mostly UM and Ice-Free planets mostly ExoCAM (`results/tables/gate_a_counts.csv`). Report D1 and D2 per GCM as well as pooled.
- **Not done:** post-hoc ASR/OLR rescaling (it would not affect `Ts`).

## Checks and decision rules
- **Gate A (after step 2, which Snowball statistics may be reported):** Count true Snowball planets in the test sets (128 `multi-partial`, 121 `multi-complete`). Rule fixed before any Snowball count was run. Classify with `Tf = 271.35 K` and the `1%` cutoff, separately for each multi subset (`standard` test set).
  - Report simulation counts, per-GCM counts, and unique `planet_id` counts that are Snowball in **all** of their runs (`n_all`) and in **at least one** run (`n_any`). List shared planets that UM and ExoCAM put in different regimes.
  - `n_all >= 10`: report per-regime rates.
  - `n_all < 10 <= n_any`: report per-regime rates labelled exploratory; lead with continuous `Delta f_open` and D1 bias.
  - `n_any < 10`: no per-regime rates; lead with continuous `Delta f_open` and D1 bias.
  - Per-GCM Snowball-row rates (true regime = Snowball), with Wilson intervals: report only when that GCM has `>= 10` Snowball runs; otherwise give raw counts. They carry the same exploratory label as the pooled rates.
  - Pooled rates are computed over simulations, with 95% intervals from a bootstrap clustered on `planet_id`, not Wilson.
  - Eyeball and Ice-Free rows follow the same minimum of 10, counted for that row (per GCM for per-GCM rates). The `n_any < 10` rule above still applies.
- **Gate B (in step 3, before any diagnostic):** Reproduce the released **seed-0** `multi-partial` `standard` RMSEs for `GPLFR` and `PCA-MLP` with upstream `evaluate.py` before any new diagnostic is computed. Reference values come from each method's `metrics_standard.json`:
  - `GPLFR` (scored on `predictions_mean.npz`): `Ts` 9.83 K, `ASR` 22.5 W m^-2, `OLR` 16.0 W m^-2.
  - `PCA-MLP`: `Ts` 12.40 K, `ASR` 26.9 W m^-2, `OLR` 19.07 W m^-2.
  - The paper reports 5-seed means (`results/scores_5seeds.csv`; GPLFR 9.89 / 22.8 / 16.1), which the released seed-0 files will not match.
  - Upstream RMSE is the mean over test planets of each planet's area-weighted RMSE, not a pooled RMSE.
- **Gate C (in step 5, threshold robustness):** For D2, only report a finding if it holds across both `Tf` values (`271.35 K`, `273.15 K`) and, for regime-based findings, both area cutoffs (`1%/99%`, `5%/95%`). D1 and D3 depend on neither.
- **Statistics:** Bootstrap over `planet_id` (never grid cells or raw rows), so UM and ExoCAM runs of the same planet are resampled together; use paired bootstrap for model comparisons. Wilson intervals for proportions assume independent trials, so apply them only to one row per `planet_id` (e.g. within a single GCM).

## Dataset notes (from `scripts/01_inspect_data.py`; rerun it for full output)

**Paths and loading**
- Upstream checkout: `../ThousandWorlds` (`thousandworlds` 2.0.0, editable install in `.venv`).
- Figures also need `cmcrameri` (2.0.2, Crameri's scientific colour maps); the shared look is in `src/plotstyle.py`.
- `tw.load(subset, protocol, data_dir=...)`; protocols are `standard` and `shared_planets` (multi subsets only).
- Bundle attributes: `X_train`, `X_test`, `Y_train`, `Y_test`, `field_mask_train`, `field_mask_test`, `train_ids`, `test_ids`, `field_names`, `raw_field_names`, `input_names`, `meta_train`, `meta_test`, `space`, `subset`, `protocol`.

**Shapes and fields**
- `Y_test`: `(planets, fields, 32 lat, 64 lon)`, float32. `X_test`: `(planets, 8)` = `T_star, F_star, radius, gravity, P_rot, P0, CO2, CH4`.
- `F_star` is `stellar_flux` in `inputs.csv` (W m^-2); this is `S0`.
- Public names: `surface_temperature` (K), `asr`, `olr` (W m^-2). Raw files use `asr_cloudy`, `olr_cloudy`.
- Fields are indexed by name: `asr`/`olr` are 21/22 in `multi-partial` (53 fields), 19/20 in the complete subsets (48 fields).

| Subset | Test simulations | Unique `planet_id` | `shared_planets` simulations / pairs | Test GCMs (UM / ExoCAM) |
|---|---|---|---|---|
| `multi-partial` | 128 | 96 | 64 / 32 | 75 / 53 |
| `multi-complete` | 121 | 90 | 62 / 31 | 74 / 47 |
| `single-complete` | 74 | 74 | - | 74 / 0 |

Each test row is a simulation. In the multi subsets, 32 (`multi-partial`) and 31 (`multi-complete`) planets appear twice, once per GCM.

**Masks:** `field_mask_test` is applied. In `multi-partial`, `Ts` exists for all test planets, `asr`/`olr` for 122/128 (shared: 63/64, leaving 31 of 32 pairs with fluxes from both GCMs; pair with `mask_exocam & mask_um`). The complete subsets have nothing missing. Missing fields are all-NaN.

**Latitude weights:** `tw.load_latitude_weights()`, shape `(32,)`, **sums to 2.0**. Weights are normalised by `w.sum()` after the longitude mean, as `tw.evaluate._lat_weights` does.

**Dayside:** true ASR is non-zero in longitude columns 16-47 (0-based) and zero elsewhere (checked per planet in every test set).

**Predictions** (`../ThousandWorlds/results/models/<subset>/<method>/`)
- Keys `predictions` `(M, planets, fields, 32, 64)`, `simulation_id`, `field_names` (public names). IDs match test order in every file present.
- Files: `predictions.npz`, `predictions_shared_planets.npz`. Probabilistic methods (`GPLFR`, `PPCA-ICM`) have `M = 64` there, plus `predictions_mean.npz` and `predictions_shared_planets_mean.npz` (`M = 1`).
- Present: all 11 methods on `multi-partial` and `multi-complete`; the 9 deterministic ones on `single-complete`.
- Full 64-sample files exist upstream only for GPLFR `multi-partial`. For PPCA-ICM (both multi subsets) and GPLFR `multi-complete`, only `_mean` files are upstream; their samples are `Ts`/`ASR`/`OLR` cuts in `data/` (fetched by `scripts/00_fetch_archive.py`, checksum and RMSE verified).
- Not downloaded: GPLFR and PPCA-ICM on `single-complete`. Do not run a bare `tw.download_baselines()`; pass `archives=[...]`.

**Probabilistic methods (`GPLFR`, `PPCA-ICM`):** the main comparison uses the `_mean` files, like the deterministic baselines and upstream point metrics. As a secondary check, use the 64 samples for expected `f_open`, regime probabilities and `<Ts^4>`-based quantities (these are nonlinear, so the two differ).

**`_mean` files** are each model's separately computed predictive mean (e.g. `mean_only=True` in `gplfr.py`), not the average of the 64 samples; the two differ.

**Unphysical values:** several emulators predict negative ASR in some grid cells. These are not clipped; they are reported under D3.

**Spectral coefficients:** unlike the grid archives, `space="spectral"` ASR/OLR are divided by `F_star`; multiply by it after `tw.to_grid`. Rule 3 applies to grid fields and predictions.

**Specific humidity:** stored truth values are non-negative and linear (not log), although upstream docs list the unit as `dex`. Not used by D1-D4.

**Reduced sample files:** ensemble samples are cut to `Ts`/`ASR`/`OLR` and stored under the untracked `data/` folder (`data/<subset>/<method>/predictions_samples_3var.npz`). Nothing reduced is written into `../ThousandWorlds/results/`; upstream `_mean` files are kept unchanged for `evaluate.py`.

**Loading predictions:** values are asserted to be finite wherever `field_mask_test` is true.

## References

Details checked against the publisher page or a search result.

- **Benchmark:** Stevenson et al. (2026), arXiv:2606.18338 (matches the upstream README).
- **THAI dry cases** (general background): Turbet et al. (2022), PSJ 3, 211, doi:10.3847/PSJ/ac6cf0.
- **THAI moist cases** (includes `planet_id` 299, the CO2-rich Hab 2 case): Sergeev et al. (2022), PSJ 3, 212, doi:10.3847/PSJ/ac6cf2.
- **Greenhouse effect:** Raval & Ramanathan (1989), Nature 342, 758-761, doi:10.1038/342758a0.
- **Eyeball climate:** Pierrehumbert (2011), ApJL 726, L8, doi:10.1088/2041-8205/726/1/L8.
- **Constraints in neural emulators:** Beucler et al. (2021), Phys. Rev. Lett. 126, 098302, doi:10.1103/PhysRevLett.126.098302. It shows that unconstrained networks can violate conservation laws; it does not show that linear-basis models preserve them.
- **Colour maps:** Crameri, F., Shephard, G. E., & Heron, P. J. (2020), *The misuse of colour in science communication*, Nature Communications 11, 5444, doi:10.1038/s41467-020-19160-7.
- **Line colours (Okabe–Ito palette):** Okabe, M., & Ito, K. (2002/2008), *Color Universal Design (CUD): How to make figures and presentations that are friendly to Colorblind people*, https://jfly.uni-koeln.de/color/.
- **Wilson score interval:** Wilson, E. B. (1927), *Probable Inference, the Law of Succession, and Statistical Inference*, JASA 22(158), 209–212, doi:10.1080/01621459.1927.10502953.
- **Cluster bootstrap:** Field, C. A., & Welsh, A. H. (2007), *Bootstrapping clustered data*, JRSS-B 69(3), 369–390, doi:10.1111/j.1467-9868.2007.00593.x; Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008), *Bootstrap-Based Improvements for Inference with Clustered Errors*, Rev. Econ. Stat. 90(3), 414–427, doi:10.1162/rest.90.3.414.
