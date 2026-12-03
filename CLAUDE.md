# Project Context: Ice Worlds or Ocean Worlds? (EGU27 Audit)

## Goal
Audit the physical and habitability-relevant fidelity of the released machine-learning baselines from the ThousandWorlds benchmark (Stevenson et al., 2026, arXiv:2606.18338), targeting EGU27 Session PS5. Phase 1 is a pure diagnostic audit on released predictions (no model training).

## Non-Negotiable Anti-Hallucination Rules
1. **Inspect before coding:** Never guess dataset keys, array shapes, units, or missing-value masks. Always read the real output of `scripts/01_inspect_data.py` before writing analysis code.
2. **Use upstream assets verbatim:** Always import ThousandWorlds' official latitude weights, test splits, and evaluation masks rather than re-implementing them.
3. **Un-normalize fluxes carefully:** ASR and OLR are stored normalized by incident flux. Verify in the ThousandWorlds source code whether the denominator is `S0` or `S0 / 4` before computing energy imbalance or Bond albedo.
4. **No sea-ice variable exists:** 2D outputs are only `Ts`, `ASR`, and `OLR`. Open-ocean fraction (`f_open`) is strictly a surface-temperature threshold proxy and must always be labeled as one.
5. **Test on fake planets first:** Every math function in `src/metrics.py` must have a passing `pytest` test in `tests/test_metrics.py` using synthetic analytical planets before touching GCM data.
6. **Never invent or transcribe numbers:** Every reported metric must be written to `results/tables/*.csv` by a script, and every figure must read strictly from those CSVs.

## Core Diagnostics (All Using Upstream Latitude Weights `w`)
- **D1 — Conditional Ts bias:** Area-weighted `(Ts_emu - Ts_GCM)` globally and on the dayside (substellar) hemisphere, binned by true global-mean `Ts` and instellation `S0`.
- **D2 — Open-ocean fraction & regimes:** `f_open = sum(w * (Ts > Tf))`. Report continuous `Delta f_open` first, then 3x3 regime confusion matrices (Snowball `<1%`, Eyeball `1–99%`, Ice-Free `>99%`) reporting both false ocean and false ice. Primary `Tf = 271.35 K` (seawater), sensitivity `273.15 K` (freshwater) and `5%/95%` cutoffs.
- **D3 — Cross-variable consistency:** In W m^-2, compute TOA imbalance (`<ASR> - <OLR>`), Bond albedo (`1 - <ASR> / (S0/4)`), and greenhouse parameter (`1 - <OLR> / (sigma * <Ts^4>)`), comparing emulators to true GCMs.
- **D4 — Inter-GCM yardstick:** On `shared-planets` (64 entries in `multi-partial`, 62 in `multi-complete`), compute the ratio of emulator error to UM-vs-ExoCAM disagreement for D1–D3.
- **Dropped:** Do NOT implement post-hoc ASR/OLR rescaling (it does not affect `Ts`).

## Verification Gates (Must Pass Before Moving On)
- **Gate A (after Step 2):** Count true Snowball planets in the test sets (128 `multi-partial`, 121 `multi-complete`). If `< 10`, drop per-regime percentage rates and lead with continuous `Delta f_open` and D1 bias.
- **Gate B (in Step 4):** Reproduce the paper's `multi-partial` RMSEs for `GPLFR` (`Ts`: 9.89 K, `ASR`: 22.8 W m^-2, `OLR`: 16.1 W m^-2) and `PCA-MLP` using upstream `evaluate.py` as reference before trusting any new diagnostic.
- **Gate C (in Step 6):** Only report a finding if it holds across both `Tf` values (`271.35 K`, `273.15 K`) and both area cutoffs (`1%/99%`, `5%/95%`).
- **Statistics:** Bootstrap over test planets (never grid cells) for confidence intervals; use paired bootstrap for model comparisons and Wilson intervals for proportions.

## Workflow Order (Work One Script at a Time)
1. `scripts/01_inspect_data.py` — Print keys, shapes, masks, weights sum, and flux normalization factor.
2. `scripts/02_check_truth.py` — Audit true GCMs (Gate A + true TOA imbalance floor).
3. `src/metrics.py` + `tests/test_metrics.py` — Implement D1–D4 + bootstrap; pass `pytest`.
4. `scripts/03_audit_models.py` — Pass Gate B, then run D1–D3 across all released baselines.
5. `scripts/04_shared_planets.py` — Run D4 on `shared-planets`.
6. `scripts/05_sensitivity.py` & `scripts/06_make_figures.py` — Run Gate C and plot from saved CSVs.

## Verified Dataset Notes (Paste `01_inspect_data.py` Output Here on Day 1)
<!-- Paste exact keys, shapes, and flux normalization details here once Step 1 runs -->