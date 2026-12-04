# Figure guide

Numbers are not repeated here; read them from the figures or [`../tables/`](../tables/README.md).
Every figure is available as PNG and PDF. Technical captions are in `captions_core.md` and
`captions_talk_and_extra.md`.

## Terms

- **Climate model (GCM):** the physics simulation treated as truth. UM and ExoCAM are the two tested.
- **Emulator:** a statistical or machine-learning model trained to reproduce a climate model's output.
- **Tidally locked:** one face always points at the star, giving a permanent day side and night side.
- **Open-ocean proxy:** surface warmer than seawater's freezing point. The data has no sea ice.
- **Snowball / Eyeball / Ice-Free:** almost no, some, or almost entirely open ocean.
- **Energy imbalance:** absorbed starlight minus emitted heat.

## Overview figures (`talk/`)

One question per figure, in plain language.

| File | Question | Reading it carefully |
|---|---|---|
| `t1_example_maps` | What do the data and errors look like? | Three examples chosen by a fixed rule; they do not show typical behaviour of every emulator. |
| `t2_open_ocean_scatter` | How good is it planet by planet? | Open ocean is a temperature proxy, not sea-ice cover. |
| `t3_where_too_warm` | Where on the planet is it too warm? | The night side is more warm-biased than the day side when pooled, and on UM for all three methods; on ExoCAM this is clear only for GPLFR. |
| `t4_snowball_scorecard` | Are frozen planets found? | Few cases; counts depend on the definition and differ between subsets. |
| `t5_accuracy_vs_physics` | Does map accuracy imply energy balance? | The grouping describes output format; it does not show the cause. |
| `t6_error_bars` | Can the uncertainty ranges be trusted? | Compare with the dashed line, not the diagonal. Coverage does not separate bias from too little spread. |
| `t7_yardstick` | How large is the error next to GCM disagreement? | Read each panel with its interval; it is not a statement that emulators match climate models in general. |

The dashed line in `t6` and `p7` lies below the diagonal because even a perfect 64-sample ensemble
covers slightly less than the stated level.

The benchmark's spread-skill ratio is computed per grid cell, a different measure from coverage of
whole-planet quantities, so the two need not agree.

## Core diagnostic figures (this folder)

`fig1_*` temperature bias, `fig2_f_open` open ocean, `fig3_radiation` radiation consistency,
`fig4_yardstick` inter-model yardstick. These are denser than the overview figures.

## Supplementary figures (`paper_extra/`)

| File | Shows |
|---|---|
| `p1_error_maps_*` | Where each method is too warm or cold (no significance shown) |
| `p2_false_ocean_ice_maps` | Where the ocean proxy is wrong |
| `p3_bias_by_stellar_flux` | Temperature bias against stellar flux, per climate model |
| `p4_confusion_*` | Which regime is mistaken for which |
| `p5_paired_comparisons` | Which method beats which, and where that depends on thresholds |
| `p6_yardstick_per_planet` | The yardstick planet by planet, including outliers |
| `p7_ensemble_coverage` | Calibration for both subsets and four quantities |

## Caveats that apply to all figures

- One released training seed; intervals reflect which planets were sampled only.
- Few Snowball and Ice-Free planets, and each regime comes mostly from one climate model.
- Many comparisons without correction for multiple testing.
- Overview figures show the `multi-partial` subset.

## Relation to the benchmark paper

The ThousandWorlds paper (Stevenson et al., arXiv:2606.18338) reports relative RMSE on shared
planets as an average of per-planet ratios over whole fields. `t7` and `fig4` use a ratio of
averages over whole-map quantities, so the numbers are not comparable with its Table 5.

## Colours

F. Crameri's Scientific colour maps (Crameri et al. 2020, doi:10.1038/s41467-020-19160-7) and the
Okabe–Ito line colours.
