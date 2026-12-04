# Figure captions

**paper_extra/p1_error_maps_multi-complete.** Average over test simulations; no significance is shown. Colour scale clipped at the 99th percentile of |error|. Dotted lines: terminator.

**paper_extra/p1_error_maps_multi-partial.** Average over test simulations; no significance is shown. Colour scale clipped at the 99th percentile of |error|. Dotted lines: terminator.

**paper_extra/p2_false_ocean_ice_maps.** False ocean: emulator above 271.35 K where the GCM is not; false ice: the reverse.

**paper_extra/p3_bias_by_stellar_flux.** Bars: 95 % planet bootstrap. Hollow markers: fewer than 10 planets, description only.

**paper_extra/p4_confusion_multi-complete.** Colour: share of each true regime (row). 271.35 K, 1 %/99 % cutoffs. Ice-Free rows have too few planets for rates (Gate A).

**paper_extra/p4_confusion_multi-partial.** Colour: share of each true regime (row). 271.35 K, 1 %/99 % cutoffs. Ice-Free rows have too few planets for rates (Gate A).

**paper_extra/p5_paired_comparisons.** 95 % paired planet bootstrap; no multiple-comparison correction; one released seed. 'No clear difference' is not evidence of equality.

**paper_extra/p6_yardstick_per_planet.** Points above the diagonal: the emulator's error exceeds the two GCMs' disagreement on that planet.

**paper_extra/p7_ensemble_coverage.** Dashed: expected coverage of a perfectly calibrated 64-sample ensemble. 95 % planet bootstrap. Interval ends count as inside, which favours coverage where many samples equal 0 or 1 (open-ocean fraction).

**talk/t1_example_maps.** One test simulation per regime (multi-partial), chosen by rule: median absolute global Ts error of GPLFR within the regime. Freezing point 271.35 K; the dataset has no sea-ice variable.

**talk/t2_open_ocean_scatter.** multi-partial test set. Open ocean = surface warmer than 271.35 K (a temperature proxy, not simulated sea ice).

**talk/t3_where_too_warm.** multi-partial, all test planets; shading: 95 % planet bootstrap. Both GCMs pooled. Night-minus-day bias (day_night_contrast.csv) is clearly positive on UM for all three methods, but on ExoCAM planets alone only for GPLFR.

**talk/t4_snowball_scorecard.** multi-partial. Definitions: freezing point 271.35 or 273.15 K, and less than 1 % or 5 % open ocean. Few Snowball planets, mostly from one GCM: small differences between methods are not meaningful.

**talk/t5_accuracy_vs_physics.** multi-partial. Temperature error: released seed-0 RMSE. Imbalance: mean |absorbed − emitted|. Grouping describes the output format; it does not prove the cause.

**talk/t6_error_bars.** multi-partial; bars: 95 % planet bootstrap. One released training seed.

**talk/t7_yardstick.** multi-partial shared planets; black bars: 95 % bootstrap on the average-based ratio. A bar crossing 1× means we cannot say which is larger.

