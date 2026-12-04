# Project Context: Ice Worlds or Ocean Worlds? (EGU27 Audit)

## Goal
Audit the physical and habitability-relevant fidelity of the released machine-learning baselines from the ThousandWorlds benchmark (Stevenson et al., 2026, arXiv:2606.18338), targeting EGU27 Session PS5. Phase 1 is a pure diagnostic audit on released predictions (no model training).

## Non-Negotiable Anti-Hallucination Rules
1. **Inspect before coding:** Never guess dataset keys, array shapes, units, or missing-value masks. Always read the real output of `scripts/01_inspect_data.py` before writing analysis code.
2. **Use upstream assets verbatim:** Always import ThousandWorlds' official latitude weights, test splits, and evaluation masks rather than re-implementing them.
3. **Do not rescale fluxes:** ASR and OLR in the dataset and released predictions are in W m^-2. Upstream divides them by `F_star` (full `S0`, not `S0 / 4`) only inside model preprocessing. Never multiply loaded values by `S0`.
4. **No sea-ice variable exists:** 2D outputs are only `Ts`, `ASR`, and `OLR`. Open-ocean fraction (`f_open`) is strictly a surface-temperature threshold proxy and must always be labeled as one.
5. **Test on fake planets first:** Every math function in `src/metrics.py` must have a passing `pytest` test in `tests/test_metrics.py` using synthetic analytical planets before touching GCM data.
6. **Never invent or transcribe numbers:** Every reported metric must be written to `results/tables/*.csv` by a script, and every figure must read strictly from those CSVs.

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
- **Dropped:** Do NOT implement post-hoc ASR/OLR rescaling (it does not affect `Ts`).

## Verification Gates (Must Pass Before Moving On)
- **Gate A (after Step 2):** Count true Snowball planets in the test sets (128 `multi-partial`, 121 `multi-complete`). Rule fixed before any Snowball count was run. Classify with `Tf = 271.35 K` and the `1%` cutoff, separately for each multi subset (`standard` test set).
  - Report simulation counts, per-GCM counts, and unique `planet_id` counts that are Snowball in **all** of their runs (`n_all`) and in **at least one** run (`n_any`). List shared planets that UM and ExoCAM put in different regimes.
  - `n_all >= 10`: report per-regime rates.
  - `n_all < 10 <= n_any`: report per-regime rates labelled exploratory; lead with continuous `Delta f_open` and D1 bias.
  - `n_any < 10`: no per-regime rates; lead with continuous `Delta f_open` and D1 bias.
  - Per-GCM Snowball-row rates (true regime = Snowball), with Wilson intervals: report only when that GCM has `>= 10` Snowball runs; otherwise give raw counts. They carry the same exploratory label as the pooled rates.
  - Pooled rates are computed over simulations, with 95% intervals from a bootstrap clustered on `planet_id`, not Wilson.
  - Eyeball and Ice-Free rows follow the same minimum of 10, counted for that row (per GCM for per-GCM rates). The `n_any < 10` rule above still applies.
- **Gate B (in Step 4):** Reproduce the released **seed-0** `multi-partial` `standard` RMSEs for `GPLFR` and `PCA-MLP` with upstream `evaluate.py` before trusting any new diagnostic. Reference values come from each method's `metrics_standard.json`:
  - `GPLFR` (scored on `predictions_mean.npz`): `Ts` 9.83 K, `ASR` 22.5 W m^-2, `OLR` 16.0 W m^-2.
  - `PCA-MLP`: `Ts` 12.40 K, `ASR` 26.9 W m^-2, `OLR` 19.07 W m^-2.
  - The paper reports 5-seed means (`results/scores_5seeds.csv`; GPLFR 9.89 / 22.8 / 16.1), which the released seed-0 files will not match.
  - Upstream RMSE is the mean over test planets of each planet's area-weighted RMSE, not a pooled RMSE.
- **Gate C (in Step 6):** For D2, only report a finding if it holds across both `Tf` values (`271.35 K`, `273.15 K`) and, for regime-based findings, both area cutoffs (`1%/99%`, `5%/95%`). D1 and D3 depend on neither.
- **Statistics:** Bootstrap over `planet_id` (never grid cells or raw rows), so UM and ExoCAM runs of the same planet are resampled together; use paired bootstrap for model comparisons. Wilson intervals for proportions assume independent trials, so apply them only to one row per `planet_id` (e.g. within a single GCM).

## Workflow Order (Work One Script at a Time)
- `scripts/00_fetch_archive.py` — Only when an archive is missing: stream it, verify, keep the `_mean` files and 3-variable sample cuts.
1. `scripts/01_inspect_data.py` — Print keys, shapes, masks, weights sum, and flux normalization factor.
2. `scripts/02_check_truth.py` — Audit true GCMs (Gate A + true TOA imbalance floor).
   - `scripts/02b_bin_counts.py` — Count true test planets per D1 bin, before any emulator result.
3. `src/metrics.py` + `tests/test_metrics.py` — Implement D1–D4 + bootstrap; pass `pytest`.
4. `scripts/03_audit_models.py` — Pass Gate B, then run D1–D3 across all released baselines.
5. `scripts/04_shared_planets.py` — Run D4 on `shared_planets`.
6. `scripts/05_sensitivity.py` & `scripts/06_make_figures.py` — Run Gate C and paired comparisons; plot the core figures from saved CSVs.
7. `scripts/07_extra_figure_data.py` & `scripts/08_extra_figures.py` — Write data for the extra figures (including ensemble calibration), then plot talk and supplementary figures from CSVs.

## Verified Dataset Notes (from `scripts/01_inspect_data.py`; rerun it for full output)

**Paths and loading**
- Upstream checkout: `../ThousandWorlds` (`thousandworlds` 2.0.0, editable install in `.venv`).
- Figures also need `cmcrameri` (2.0.2, Crameri's scientific colour maps); the shared look is in `src/plotstyle.py`.
- `tw.load(subset, protocol, data_dir=...)`; protocols are `standard` and `shared_planets` (multi subsets only).
- Bundle attributes: `X_train`, `X_test`, `Y_train`, `Y_test`, `field_mask_train`, `field_mask_test`, `train_ids`, `test_ids`, `field_names`, `raw_field_names`, `input_names`, `meta_train`, `meta_test`, `space`, `subset`, `protocol`.

**Shapes and fields**
- `Y_test`: `(planets, fields, 32 lat, 64 lon)`, float32. `X_test`: `(planets, 8)` = `T_star, F_star, radius, gravity, P_rot, P0, CO2, CH4`.
- `F_star` is `stellar_flux` in `inputs.csv` (W m^-2); this is `S0`.
- Public names: `surface_temperature` (K), `asr`, `olr` (W m^-2). Raw files use `asr_cloudy`, `olr_cloudy`.
- Index fields by name: `asr`/`olr` are 21/22 in `multi-partial` (53 fields), 19/20 in the complete subsets (48 fields).

| Subset | Test simulations | Unique `planet_id` | `shared_planets` simulations / pairs | Test GCMs (UM / ExoCAM) |
|---|---|---|---|---|
| `multi-partial` | 128 | 96 | 64 / 32 | 75 / 53 |
| `multi-complete` | 121 | 90 | 62 / 31 | 74 / 47 |
| `single-complete` | 74 | 74 | - | 74 / 0 |

Each test row is a simulation. In the multi subsets, 32 (`multi-partial`) and 31 (`multi-complete`) planets appear twice, once per GCM.

**Masks:** apply `field_mask_test`. In `multi-partial`, `Ts` exists for all test planets, `asr`/`olr` for 122/128 (shared: 63/64, leaving 31 of 32 pairs with fluxes from both GCMs; pair with `mask_exocam & mask_um`). The complete subsets have nothing missing. Missing fields are all-NaN.

**Latitude weights:** `tw.load_latitude_weights()`, shape `(32,)`, **sums to 2.0**. Normalize by `w.sum()` after the longitude mean, as `tw.evaluate._lat_weights` does.

**Dayside:** true ASR is non-zero in longitude columns 16-47 (0-based) and zero elsewhere (checked per planet in every test set).

**Predictions** (`../ThousandWorlds/results/models/<subset>/<method>/`)
- Keys `predictions` `(M, planets, fields, 32, 64)`, `simulation_id`, `field_names` (public names). IDs match test order in every file present.
- Files: `predictions.npz`, `predictions_shared_planets.npz`. Probabilistic methods (`GPLFR`, `PPCA-ICM`) have `M = 64` there, plus `predictions_mean.npz` and `predictions_shared_planets_mean.npz` (`M = 1`).
- Present: all 11 methods on `multi-partial` and `multi-complete`; the 9 deterministic ones on `single-complete`.
- Full 64-sample files exist upstream only for GPLFR `multi-partial`. For PPCA-ICM (both multi subsets) and GPLFR `multi-complete`, only `_mean` files are upstream; their samples are `Ts`/`ASR`/`OLR` cuts in `data/` (fetched by `scripts/00_fetch_archive.py`, checksum and RMSE verified).
- Not downloaded: GPLFR and PPCA-ICM on `single-complete`. Do not run a bare `tw.download_baselines()`; pass `archives=[...]`.

**Probabilistic methods (`GPLFR`, `PPCA-ICM`):** the main comparison uses the `_mean` files, like the deterministic baselines and upstream point metrics. As a secondary check, use the 64 samples for expected `f_open`, regime probabilities and `<Ts^4>`-based quantities (these are nonlinear, so the two differ).

**`_mean` files** are each model's separately computed predictive mean (e.g. `mean_only=True` in `gplfr.py`), not the average of the 64 samples; the two differ.

**Unphysical values:** several emulators predict negative ASR in some grid cells. Do not clip silently; report it under D3.

**Spectral coefficients:** unlike the grid archives, `space="spectral"` ASR/OLR are divided by `F_star`; multiply by it after `tw.to_grid`. Rule 3 applies to grid fields and predictions.

**Specific humidity:** stored truth values are non-negative and linear (not log), although upstream docs list the unit as `dex`. Not used by D1-D4.

**Reduced sample files:** if ensemble samples are cut to `Ts`/`ASR`/`OLR`, save them under this repo's gitignored `data/` folder with a distinct name (e.g. `data/<subset>/<method>/predictions_samples_3var.npz`). Never overwrite or add reduced files under `../ThousandWorlds/results/`; keep upstream `_mean` files verbatim for `evaluate.py`.

**Downloading missing archives:** no temporary `.tar.gz` may be left behind. Prefer streaming the archive without saving it. If `hf_hub_download` is used, delete that archive from `%USERPROFILE%\.cache\huggingface\hub\` (the snapshot entry and any blob it points to) once its checks pass, and delete any temporary full sample file after slicing. Remove only files that the run itself created, and report free disk space before and after.

**Loading predictions (Step 4):** assert that values are finite wherever `field_mask_test` is true.

## References for the abstract and paper

Checked against the publisher page or search result unless marked otherwise.

- **Benchmark:** Stevenson et al. (2026), arXiv:2606.18338 (matches the upstream README).
- **THAI dry cases** (general background): Turbet et al. (2022), PSJ 3, 211, doi:10.3847/PSJ/ac6cf0.
- **THAI moist cases** (cite for `planet_id` 299, CO2-rich Hab 2): Sergeev et al. (2022), PSJ 3, 212, doi:10.3847/PSJ/ac6cf2.
- **Greenhouse effect:** Raval & Ramanathan (1989), Nature 342, 758-761, doi:10.1038/342758a0.
- **Eyeball climate:** Pierrehumbert (2011), ApJL 726, L8, doi:10.1088/2041-8205/726/1/L8.
- **Constraints in neural emulators:** Beucler et al. (2021), Phys. Rev. Lett. 126, 098302, doi:10.1103/PhysRevLett.126.098302. It shows that unconstrained networks can violate conservation laws; it does not show that linear-basis models preserve them.
- **Colour maps:** Crameri, F., Shephard, G. E., & Heron, P. J. (2020), *The misuse of colour in science communication*, Nature Communications 11, 5444, doi:10.1038/s41467-020-19160-7.
- **Line colours (Okabe–Ito palette):** Okabe, M., & Ito, K. (2002/2008), *Color Universal Design (CUD): How to make figures and presentations that are friendly to Colorblind people*, https://jfly.uni-koeln.de/color/.
- **Wilson score interval:** Wilson, E. B. (1927), *Probable Inference, the Law of Succession, and Statistical Inference*, JASA 22(158), 209–212, doi:10.1080/01621459.1927.10502953.
- **Cluster bootstrap:** Field, C. A., & Welsh, A. H. (2007), *Bootstrapping clustered data*, JRSS-B 69(3), 369–390, doi:10.1111/j.1467-9868.2007.00593.x; Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008), *Bootstrap-Based Improvements for Inference with Clustered Errors*, Rev. Econ. Stat. 90(3), 414–427, doi:10.1162/rest.90.3.414.
