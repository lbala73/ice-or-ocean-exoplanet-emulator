# Figure guide

Numbers are deliberately not repeated here; read them from the figures or `results/tables/`.
Every figure is available as PNG (slides) and PDF (print).

Captions, with the technical detail kept off the figures, are in `captions_core.md` and
`captions_talk_and_extra.md`. Colours: Crameri's Scientific colour maps (cite Crameri et al.
2020, Nature Communications, doi:10.1038/s41467-020-19160-7) and the Okabe-Ito line colours.

## Words to explain once, early in the talk

- **Climate model (GCM):** the physics simulation treated as truth. UM and ExoCAM are two of them.
- **Emulator:** a machine-learning shortcut trained to reproduce a climate model's output.
- **Tidally locked:** one face always points at the star, so there is a permanent day and night side.
- **Open-ocean proxy:** surface warmer than seawater's freezing point. The data has no sea ice.
- **Snowball / Eyeball / Ice-Free:** almost no, some, or almost entirely open ocean.
- **Energy imbalance:** absorbed starlight minus emitted heat.

## Talk slides (`talk/`)

Suggested order. Each answers one question.

| File | Message | Safe to say | Do not say |
|---|---|---|---|
| `t1_example_maps` | What the data and the errors look like | Examples were chosen by a fixed rule | That three planets show typical behaviour of every emulator |
| `t2_open_ocean_scatter` | Planet-by-planet skill | Most points cluster near the diagonal for the better emulators, with some large misses | That open ocean means simulated sea-ice cover |
| `t3_where_too_warm` | Warm bias is larger at night | True for the pooled test set | That it holds for both climate models; for these methods it does not hold clearly on ExoCAM |
| `t4_snowball_scorecard` | Frozen worlds are partly missed | Counts depend on the definition | That one good emulator beats another by a planet or two |
| `t5_accuracy_vs_physics` | Map accuracy and energy balance are different things | Direct-field neural networks show much larger imbalance here | That the network design is proven to be the cause |
| `t6_error_bars` | PPCA-ICM ranges are too narrow; GPLFR is much better, with some shortfall for open ocean | PPCA-ICM is clearly overconfident at the wider ranges; GPLFR temperature coverage is consistent with a perfect 64-sample ensemble; GPLFR open ocean falls below it at the 90 % range | That GPLFR is proven well calibrated, or why the open-ocean shortfall happens (bias and too little spread are not separated) |
| `t7_yardstick` | Error compared with climate-model disagreement | Use panel by panel, with the bars | That emulators are "as good as" climate models in general |

For a short talk: `t1`, `t3` or `t4`, `t5`, `t6`, `t7`.

The dashed line on `t6` and `p7` is not the diagonal: with 64 samples even a perfect ensemble
covers slightly less than the stated level.

The benchmark's spread-skill ratio is computed per grid cell, a different measure from coverage of
whole-planet quantities, so the two need not agree.

## Core diagnostic figures (this folder)

`fig1_*` temperature bias, `fig2_f_open` open ocean, `fig3_radiation` radiation consistency,
`fig4_yardstick` inter-model yardstick. Dense; for the paper.

## Extra paper / backup figures (`paper_extra/`)

| File | Shows |
|---|---|
| `p1_error_maps_*` | Where each method is too warm or cold (no significance shown) |
| `p2_false_ocean_ice_maps` | Where the ocean proxy is wrong: mostly around the ice edge |
| `p3_bias_by_stellar_flux` | Temperature bias against stellar flux, per climate model |
| `p4_confusion_*` | Which regime is mistaken for which |
| `p5_paired_comparisons` | Which method beats which, and where that depends on thresholds |
| `p6_yardstick_per_planet` | The yardstick planet by planet; shows the outliers |
| `p7_ensemble_coverage` | Calibration for both subsets and four quantities |

## Caveats that apply to all figures

- One released training seed; intervals reflect which planets were sampled only.
- Few Snowball and Ice-Free planets, and each regime comes mostly from one climate model.
- Many comparisons without correction for multiple testing.
- Talk figures show the `multi-partial` subset; check the other subset before generalising.

## Relation to the benchmark paper

The ThousandWorlds paper (Stevenson et al., arXiv:2606.18338) reports relative RMSE on shared
planets as an average of per-planet ratios over whole fields. `t7` and `fig4` use a ratio of
averages over whole-map quantities, so the numbers are not comparable with its Table 5.

## Rebuild

```
scripts/06_make_figures.py          core figures
scripts/07_extra_figure_data.py     data for the extra figures
scripts/08_extra_figures.py         talk and extra figures
```
